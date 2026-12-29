"""spatial mapping-07 / spatial mapping-09: Versioned persistent chunked world format (.rvworld), WAL crash recovery, and streaming export."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from kineticworld.mapping.spatial.chunk import (
    ChunkMetadata,
    ChunkPayload,
    SpatialChunk,
    SpatialChunkMap,
)
from kineticworld.mapping.spatial.confidence import ObservationQuality
from kineticworld.mapping.spatial.coords import ChunkKey, WorldOriginRef, local_to_world_np
from kineticworld.mapping.spatial.lod import (
    LOD_COARSE,
    LOD_MEDIUM,
    ChunkLODMetadata,
    ChunkLODTier,
    build_chunk_lods,
)

RVWORLD_FORMAT_VERSION = 2
SH_C0 = 0.28209479177387814


class ManifestError(RuntimeError):
    """Raised when persistent world manifest is missing or fails checksum validation."""


class CorruptChunkError(RuntimeError):
    """Raised when a chunk file fails SHA256 integrity verification on read."""


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.name}.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{threading.get_ident()}_{path.name}"
    try:
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _manifest_digest(body: dict[str, Any]) -> str:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class PersistentWorldStore:
    """Level-3 SSD persistent chunk store with atomic manifests, SHA256 chunk verification, and WAL recovery."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).expanduser()
        self.chunks_dir = self.root / "chunks"
        self.wal_dir = self.root / "wal"
        self.manifest_path = self.root / "manifest.json"
        self._lock = threading.Lock()
        self.recovered_incomplete_txn: dict[str, Any] | None = None
        self.write_bytes_total: int = 0
        self.read_bytes_total: int = 0

    def ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.wal_dir.mkdir(parents=True, exist_ok=True)

    def chunk_path(self, key: ChunkKey) -> Path:
        return self.chunks_dir / f"{key.id_str}.npz"

    def write_chunk(self, ch: SpatialChunk, expected_digest: str | None = None) -> tuple[Path, str]:
        """Atomically persist chunk arrays + LOD tiers to SSD without partial file exposure."""
        if ch.payload is None:
            raise ValueError(f"cannot persist chunk {ch.key} with unloaded payload")
        self.ensure_dirs()
        p = ch.payload
        digest = p.compute_sha256() if expected_digest is None else expected_digest
        arrays: dict[str, Any] = {
            "local_xyz": p.local_xyz.astype(np.float32),
            "rgb": p.rgb.astype(np.uint8),
            "radius": p.radius.astype(np.float16),
            "q": p.q.astype(np.float16),
            "n_obs": p.n_obs.astype(np.float32),
            "t_seen": p.t_seen.astype(np.float64),
            "farflag": p.farflag.astype(bool),
            "quality_kind": p.quality_kind.astype(np.uint8),
            "confidence": p.confidence.astype(np.float32),
            "sha256": np.array(digest),
            "version": np.array(int(ch.meta.version), dtype=np.int64),
        }
        if p.lods:
            for lv in (LOD_MEDIUM, LOD_COARSE):
                if lv in p.lods:
                    t = p.lods[lv]
                    arrays[f"lod{lv}_xyz"] = t.local_xyz.astype(np.float32)
                    arrays[f"lod{lv}_rgb"] = t.rgb.astype(np.uint8)
                    arrays[f"lod{lv}_rad"] = t.radius.astype(np.float16)
                    arrays[f"lod{lv}_conf"] = t.confidence.astype(np.float32)
        fpath = self.chunk_path(ch.key)
        _atomic_write_npz(fpath, **arrays)
        self.write_bytes_total += int(fpath.stat().st_size)
        return fpath, digest

    def read_chunk(self, key: ChunkKey, expected_sha256: str | None = None) -> ChunkPayload:
        """Load and strictly SHA256-verify a chunk file from SSD (never silently accept corrupted bytes)."""
        fpath = self.chunk_path(key)
        if not fpath.exists():
            raise FileNotFoundError(f"missing chunk file {fpath}")
        try:
            with np.load(fpath, allow_pickle=False) as z:
                lods: dict[int, ChunkLODTier] = {}
                for lv in (LOD_MEDIUM, LOD_COARSE):
                    if f"lod{lv}_xyz" in z:
                        lods[lv] = ChunkLODTier(
                            level=lv,
                            local_xyz=np.array(z[f"lod{lv}_xyz"], dtype=np.float32, copy=True),
                            rgb=np.array(z[f"lod{lv}_rgb"], dtype=np.uint8, copy=True),
                            radius=np.array(z[f"lod{lv}_rad"], dtype=np.float16, copy=True),
                            confidence=np.array(z[f"lod{lv}_conf"], dtype=np.float32, copy=True),
                        )
                payload = ChunkPayload(
                    local_xyz=np.array(z["local_xyz"], dtype=np.float32, copy=True),
                    rgb=np.array(z["rgb"], dtype=np.uint8, copy=True),
                    radius=np.array(z["radius"], dtype=np.float16, copy=True),
                    q=np.array(z["q"], dtype=np.float16, copy=True),
                    n_obs=np.array(z["n_obs"], dtype=np.float32, copy=True),
                    t_seen=np.array(z["t_seen"], dtype=np.float64, copy=True),
                    farflag=np.array(z["farflag"], dtype=bool, copy=True),
                    quality_kind=np.array(z["quality_kind"], dtype=np.uint8, copy=True),
                    confidence=np.array(z["confidence"], dtype=np.float32, copy=True),
                    lods=lods if lods else None,
                )
                file_sha = str(z["sha256"].item()) if "sha256" in z else ""
        except CorruptChunkError:
            raise
        except Exception as exc:
            raise CorruptChunkError(f"failed decoding chunk {key.id_str}: {exc}") from exc

        actual_sha = payload.compute_sha256()
        if file_sha and actual_sha != file_sha:
            raise CorruptChunkError(
                f"chunk {key.id_str} internal SHA256 mismatch ({actual_sha[:12]} != {file_sha[:12]})"
            )
        if expected_sha256 and actual_sha != expected_sha256:
            raise CorruptChunkError(
                f"chunk {key.id_str} manifest SHA256 mismatch ({actual_sha[:12]} != {expected_sha256[:12]})"
            )
        self.read_bytes_total += int(fpath.stat().st_size)
        return payload

    def read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            raise ManifestError(f"missing manifest: {self.manifest_path}")
        try:
            doc = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ManifestError(f"unparseable manifest {self.manifest_path}: {exc}") from exc
        if not isinstance(doc, dict) or "body" not in doc or "manifest_sha256" not in doc:
            raise ManifestError("malformed manifest envelope")
        actual = _manifest_digest(doc["body"])
        if actual != doc["manifest_sha256"]:
            raise ManifestError(
                f"manifest checksum mismatch ({actual[:12]} != {doc['manifest_sha256'][:12]})"
            )
        return doc["body"]

    def save_world(
        self,
        chunk_map: SpatialChunkMap,
        keys: Iterable[ChunkKey] | None = None,
        build_lods: bool = True,
        dynamic_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist whole world or partial dirty chunks atomically using WAL + atomic manifest swap."""
        if hasattr(chunk_map, "materialize_all_pending") and not getattr(
            chunk_map, "_in_txn", False
        ):
            chunk_map.materialize_all_pending()
        if (
            keys is None
            and hasattr(chunk_map, "flush_archived_tails")
            and not getattr(chunk_map, "_in_txn", False)
        ):
            chunk_map.flush_archived_tails(build_lods=build_lods, compute_sha=False)
        with self._lock:
            self.ensure_dirs()
            chunks_src = (
                chunk_map.committed_chunks_view()
                if hasattr(chunk_map, "committed_chunks_view")
                and getattr(chunk_map, "_in_txn", False)
                else chunk_map.chunks
            )
            target_keys = list(chunks_src.keys()) if keys is None else list(keys)
            # Load prior manifest chunk metadata if performing incremental save so untouched chunks stay indexed
            prior_chunks_meta: dict[str, dict[str, Any]] = {}
            txn_seq = 1
            if self.manifest_path.exists():
                try:
                    prev_body = self.read_manifest()
                    prior_chunks_meta = dict(prev_body.get("chunks", {}))
                    txn_seq = int(prev_body.get("txn_seq", 0)) + 1
                except ManifestError:
                    prior_chunks_meta = {}

            wal_path = self.wal_dir / "txn_active.json"
            wal_rec = {
                "txn_seq": txn_seq,
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "keys": [k.id_str for k in target_keys],
            }
            _atomic_write_bytes(wal_path, json.dumps(wal_rec, indent=2).encode("utf-8"))

            written_chunks = 0
            for k in target_keys:
                ch = chunks_src.get(k)
                if ch is None:
                    prior_chunks_meta.pop(k.id_str, None)
                    cpath = self.chunk_path(k)
                    if cpath.exists():
                        cpath.unlink()
                    continue
                if ch.payload is None:
                    # Still cached on disk already
                    if k.id_str not in prior_chunks_meta:
                        prior_chunks_meta[k.id_str] = ch.meta.to_dict()
                    continue
                if build_lods:
                    ch.ensure_lods(chunk_map.voxel_m)
                _, digest = self.write_chunk(ch)
                ch.meta = replace(ch.meta, sha256=digest, persisted=True, dirty=False)
                prior_chunks_meta[k.id_str] = ch.meta.to_dict()
                written_chunks += 1

            # Sync metadata for any active chunks not already in prior_chunks_meta
            for k, ch in chunks_src.items():
                if k.id_str not in prior_chunks_meta and not ch.meta.dirty:
                    prior_chunks_meta[k.id_str] = ch.meta.to_dict()

            total_pts = sum(int(m.get("n_points", 0)) for m in prior_chunks_meta.values())
            body = {
                "format_version": RVWORLD_FORMAT_VERSION,
                "world_ref": chunk_map.world_ref.to_dict(),
                "chunk_size_m": float(chunk_map.chunk_size_m),
                "voxel_m": float(chunk_map.voxel_m),
                "keep": str(chunk_map.keep),
                "color_fuse": bool(chunk_map.color_fuse),
                "map_version": int(chunk_map.version),
                "txn_seq": int(txn_seq),
                "total_points": int(total_pts),
                "dynamic_meta": dynamic_meta or {},
                "chunks": prior_chunks_meta,
            }
            envelope = {"body": body, "manifest_sha256": _manifest_digest(body)}
            _atomic_write_bytes(self.manifest_path, json.dumps(envelope, indent=2).encode("utf-8"))
            wal_path.unlink(missing_ok=True)
            return {
                "txn_seq": txn_seq,
                "written_chunks": written_chunks,
                "total_chunks": len(prior_chunks_meta),
                "total_points": total_pts,
            }

    def load_world(
        self,
        load_payloads: bool = False,
        verify_checksums: bool = True,
        recover_wal: bool = True,
    ) -> SpatialChunkMap:
        """Open a persisted .rvworld directory, verify manifest & WAL crash state, and load metadata or chunks."""
        with self._lock:
            wal_path = self.wal_dir / "txn_active.json"
            if wal_path.exists():
                try:
                    self.recovered_incomplete_txn = json.loads(wal_path.read_text(encoding="utf-8"))
                except Exception:
                    self.recovered_incomplete_txn = {"raw": True}
                if recover_wal:
                    # Clean interrupted staging temp files while retaining valid committed manifest
                    for tmp in self.chunks_dir.glob(".tmp_*"):
                        try:
                            tmp.unlink(missing_ok=True)
                        except OSError:
                            pass
            body = self.read_manifest()
            ref = WorldOriginRef.from_dict(body["world_ref"])
            cmap = SpatialChunkMap(
                chunk_size_m=float(body["chunk_size_m"]),
                voxel_m=float(body["voxel_m"]),
                keep=str(body.get("keep", "best")),
                color_fuse=bool(body.get("color_fuse", True)),
                world_ref=ref,
            )
            cmap.version = int(body.get("map_version", 0))
            for _cid, md in body.get("chunks", {}).items():
                meta = ChunkMetadata.from_dict(md)
                if load_payloads:
                    payload = self.read_chunk(
                        meta.key, expected_sha256=meta.sha256 if verify_checksums else None
                    )
                    ch = SpatialChunk(
                        meta=replace(meta, residency="CPU_CACHE", persisted=True, dirty=False),
                        payload=payload,
                    )
                else:
                    ch = SpatialChunk(
                        meta=replace(meta, residency="SSD_PERSISTED", persisted=True, dirty=False),
                        payload=None,
                    )
                cmap.chunks[meta.key] = ch
            return cmap

    def ssd_bytes(self) -> int:
        if not self.root.exists():
            return 0
        tot = 0
        for p in self.root.rglob("*"):
            if p.is_file():
                tot += int(p.stat().st_size)
        return tot

    def verify_all_chunks_streaming(
        self,
        verify_checksums: bool = True,
        raise_on_error: bool = True,
        expected_total_points: int | None = None,
    ) -> dict[str, Any]:
        """Verify 100% of manifest entries, chunk uniqueness, and SHA256 payloads in bounded O(1-chunk) RAM."""
        body = self.read_manifest()
        chunks_dict = body.get("chunks", {})
        manifest_total = int(body.get("total_points", 0))
        seen_keys: set[ChunkKey] = set()
        seen_ids: set[str] = set()
        verified_chunks = 0
        verified_points = 0
        max_chunk_pts = 0
        corrupted: list[str] = []
        missing: list[str] = []
        mismatched_counts: list[str] = []
        aggregate_hash = hashlib.sha256()

        for cid, md in chunks_dict.items():
            meta = ChunkMetadata.from_dict(md)
            if meta.key in seen_keys or meta.chunk_id in seen_ids or meta.chunk_id != cid:
                corrupted.append(f"duplicate_or_invalid_key:{cid}")
                if raise_on_error:
                    raise CorruptChunkError(f"duplicate or invalid chunk identity {cid}")
                continue
            seen_keys.add(meta.key)
            seen_ids.add(meta.chunk_id)

            try:
                payload = self.read_chunk(
                    meta.key, expected_sha256=meta.sha256 if verify_checksums else None
                )
            except FileNotFoundError:
                missing.append(cid)
                if raise_on_error:
                    raise
                continue
            except CorruptChunkError:
                corrupted.append(cid)
                if raise_on_error:
                    raise
                continue

            n_p = int(len(payload))
            if n_p != int(meta.n_points):
                mismatched_counts.append(f"{cid}:{n_p}!={meta.n_points}")
                if raise_on_error:
                    raise CorruptChunkError(
                        f"chunk {cid} point count mismatch {n_p} != {meta.n_points}"
                    )
            aggregate_hash.update(f"{cid}:{n_p}:{meta.sha256};".encode("ascii"))
            verified_chunks += 1
            verified_points += n_p
            if n_p > max_chunk_pts:
                max_chunk_pts = n_p
            del payload

        manifest_complete = verified_chunks == len(chunks_dict) and not missing and not corrupted
        conservation_ok = (
            manifest_complete
            and not mismatched_counts
            and verified_points == manifest_total
            and (expected_total_points is None or verified_points == int(expected_total_points))
        )
        if raise_on_error and not conservation_ok:
            raise CorruptChunkError(
                f"world verification failed: verified={verified_points} manifest={manifest_total} "
                f"missing={len(missing)} corrupted={len(corrupted)} mismatch={len(mismatched_counts)}"
            )
        return {
            "manifest_chunks": len(chunks_dict),
            "verified_chunks": verified_chunks,
            "verified_points": verified_points,
            "manifest_total_points": manifest_total,
            "unique_chunks_ok": len(seen_keys) == len(chunks_dict),
            "manifest_complete": bool(manifest_complete),
            "all_checksums_verified": bool(
                verify_checksums and manifest_complete and not corrupted
            ),
            "conservation_ok": bool(conservation_ok),
            "max_chunk_points": int(max_chunk_pts),
            "missing_chunks": missing,
            "corrupted_chunks": corrupted,
            "mismatched_counts": mismatched_counts,
            "digest_sha256": aggregate_hash.hexdigest(),
        }


def export_world_streaming_ply(
    store: PersistentWorldStore,
    out_ply: str | Path,
    opacity: float = 0.95,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    """Stream chunks one-by-one from SSD into a standard Gaussian splat binary .ply (safe at 100M+ pts)."""
    body = store.read_manifest()
    chunks_meta = [ChunkMetadata.from_dict(v) for v in body.get("chunks", {}).values()]
    total_pts = sum(m.n_points for m in chunks_meta)
    names = [
        "x",
        "y",
        "z",
        "nx",
        "ny",
        "nz",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    dtype = np.dtype([(k, "<f4") for k in names])
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {total_pts}\n"
        + "".join(f"property float {k}\n" for k in names)
        + "end_header\n"
    ).encode("ascii")

    out_path = Path(out_ply).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".tmp_{out_path.name}.{os.getpid()}"
    op_logit = float(np.log(opacity / (1.0 - opacity)))
    written = 0
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(header)
            for meta in chunks_meta:
                if meta.n_points == 0:
                    continue
                p = store.read_chunk(
                    meta.key, expected_sha256=meta.sha256 if verify_checksums else None
                )
                w = local_to_world_np(
                    p.local_xyz, np.asarray(meta.origin, dtype=np.float64), out_dtype=np.float32
                )
                n = len(w)
                buf = np.zeros(n, dtype=dtype)
                buf["x"], buf["y"], buf["z"] = w[:, 0], w[:, 1], w[:, 2]
                col = (p.rgb.astype(np.float32) / 255.0 - 0.5) / SH_C0
                buf["f_dc_0"], buf["f_dc_1"], buf["f_dc_2"] = col[:, 0], col[:, 1], col[:, 2]
                buf["opacity"] = op_logit
                sc = np.log(np.clip(p.radius.astype(np.float32), 1e-3, None))
                buf["scale_0"] = buf["scale_1"] = buf["scale_2"] = sc
                buf["rot_0"] = 1.0
                fh.write(buf.tobytes())
                written += n
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {"ply_path": str(out_path), "points": written, "bytes": int(out_path.stat().st_size)}


def migrate_monolithic_world(
    legacy_dir: str | Path,
    out_world_dir: str | Path,
    chunk_size_m: float = 32.0,
    voxel_m: float = 0.04,
    scene_id: str = "migrated_p7",
    batch_points: int = 2_000_000,
) -> tuple[PersistentWorldStore, dict[str, Any]]:
    """Migrate a runtime reliability/runtime reliability monolithic `world_map.npz` / `static.npz` directory into spatial mapping `.rvworld` chunks."""
    ld = Path(legacy_dir).expanduser()
    src_npz = ld / "world_map.npz"
    if not src_npz.exists():
        src_npz = ld / "static.npz"
    if not src_npz.exists():
        raise FileNotFoundError(f"no legacy world_map.npz or static.npz in {ld}")

    cmap = SpatialChunkMap(
        chunk_size_m=chunk_size_m,
        voxel_m=voxel_m,
        keep="best",
        world_ref=WorldOriginRef(scene_id=scene_id, crs_name="legacy_p7_world"),
    )
    with np.load(src_npz) as z:
        xyz = z["xyz"]
        rgb = z["rgb"]
        rad = z["radius"]
        n = int(len(xyz))
        for start in range(0, n, batch_points):
            end = min(start + batch_points, n)
            cmap.insert_world_points(
                xyz[start:end],
                rgb[start:end],
                rad[start:end],
                t_now=0.0,
                quality_kind=np.full(
                    (end - start,), int(ObservationQuality.REAL_CONFIRMED), dtype=np.uint8
                ),
                build_lods=True,
            )
    store = PersistentWorldStore(out_world_dir)
    res = store.save_world(cmap, build_lods=True)
    res["source_points"] = n
    res["migrated_points"] = cmap.total_points()
    return store, res
