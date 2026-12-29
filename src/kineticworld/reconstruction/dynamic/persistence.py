"""dynamic reconstruction-08: 4D dynamic `.rvworld` persistence, SHA256 verification, causal/offline replay, and selective exports."""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from kineticworld.reconstruction.dynamic.motion import rot_to_yaw_np, wrap_angle_rad, yaw_to_rot_np
from kineticworld.mapping.spatial.confidence import ObservationQuality
from kineticworld.mapping.spatial.persistence import (
    SH_C0,
    PersistentWorldStore,
    _atomic_write_bytes,
    _atomic_write_npz,
)

DYNAMIC_FORMAT_VERSION = 2


class CorruptDynamicRecordError(RuntimeError):
    """Raised when a dynamic index, trajectory, or object geometry file fails integrity checks."""


class CausalHistoryUnavailableError(RuntimeError):
    """Raised when exact causal historical scene reconstruction is requested on a save lacking temporal revisions."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _arrays_digest(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[k])
        h.update(k.encode("utf-8"))
        h.update(str(arr.dtype).encode("ascii"))
        h.update(str(arr.shape).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


class DynamicWorldRecorder:
    """Bounded incremental collector of trajectories, lifecycle logs, and versioned 4D scene revisions."""

    def __init__(
        self,
        max_traj_per_obj: int = 2048,
        min_sample_dt_ns: int = 40_000_000,
        max_obj_revisions_per_obj: int = 48,
        max_static_revisions: int = 64,
        max_static_history_bytes: int = 256 * 1024 * 1024,
        min_large_static_rev_dt_ns: int = 500_000_000,
    ) -> None:
        self.max_traj_per_obj = max(16, int(max_traj_per_obj))
        self.min_sample_dt_ns = max(0, int(min_sample_dt_ns))
        self.max_obj_revisions_per_obj = max(4, int(max_obj_revisions_per_obj))
        self.max_static_revisions = max(4, int(max_static_revisions))
        self.max_static_history_bytes = max(1024 * 1024, int(max_static_history_bytes))
        self.min_large_static_rev_dt_ns = max(0, int(min_large_static_rev_dt_ns))
        self.object_meta: dict[int, dict[str, Any]] = {}
        self.trajectories: dict[int, list[dict[str, Any]]] = {}
        self.canonical_geom: dict[int, dict[str, Any]] = {}
        self.object_revisions: dict[int, list[dict[str, Any]]] = {}
        self.object_state_history: dict[int, list[dict[str, Any]]] = {}
        self.static_snapshots: list[dict[str, Any]] = []
        self.static_chunk_revs: dict[str, dict[str, Any]] = {}
        self._last_chunk_ref_by_id: dict[str, tuple[int, str]] = {}
        self._last_static_snap_ns: int | None = None
        self.history_valid_from_ns: int | None = None
        self.history_truncated: bool = False
        self._bound_spatial_map: Any = None
        self.nonrigid_meta: dict[str, Any] = {"keyframes_recorded": 0, "max_points_observed": 0}
        self.time_min_ns: int | None = None
        self.time_max_ns: int | None = None
        self._last_sample_ns: dict[int, int] = {}
        self._lock = threading.Lock()

    def bind_spatial_map(self, spatial_map: Any) -> None:
        with self._lock:
            self._bound_spatial_map = spatial_map

    def _evict_oldest_static_snapshot_locked(self) -> bool:
        if len(self.static_snapshots) <= 1:
            return False
        self.static_snapshots.pop(0)
        self.history_truncated = True
        self.history_valid_from_ns = int(self.static_snapshots[0]["ts_ns"])
        referenced = set()
        for s in self.static_snapshots:
            referenced.update(s["chunks"].values())
        for dead in [k for k in list(self.static_chunk_revs.keys()) if k not in referenced]:
            self.static_chunk_revs.pop(dead, None)
        return True

    def _record_static_state_locked(self, t_ns: int, spatial_map: Any, force: bool = False) -> None:
        if spatial_map is None:
            return
        chunks_view = (
            spatial_map.committed_chunks_view()
            if hasattr(spatial_map, "committed_chunks_view")
            else getattr(spatial_map, "chunks", {})
        )
        if not chunks_view:
            return
        total_pts = sum(int(getattr(ch.meta, "n_points", 0)) for ch in chunks_view.values())
        if (
            not force
            and total_pts >= 200_000
            and self._last_static_snap_ns is not None
            and (t_ns - self._last_static_snap_ns) < self.min_large_static_rev_dt_ns
        ):
            return

        snap_chunks: dict[str, str] = {}
        changed_any = len(self.static_snapshots) == 0
        for key, ch in chunks_view.items():
            cid = str(ch.meta.chunk_id)
            ver = int(ch.meta.version)
            cached = self._last_chunk_ref_by_id.get(cid)
            if cached is not None and cached[0] == ver and cached[1] in self.static_chunk_revs:
                snap_chunks[cid] = cached[1]
                continue
            payload = ch.payload
            if payload is None and hasattr(spatial_map, "_get_payload"):
                payload = spatial_map._get_payload(key, allow_ssd=False)
            if payload is None:
                continue
            changed_any = True
            ref_id = f"{cid}_v{ver}_{t_ns}"
            if ref_id in self.static_chunk_revs:
                ref_id = f"{ref_id}_{len(self.static_chunk_revs)}"
            self.static_chunk_revs[ref_id] = {
                "ref_id": ref_id,
                "chunk_id": cid,
                "key": key,
                "version": ver,
                "origin": [float(x) for x in ch.origin_np],
                "payload": payload,
                "ts_ns": int(t_ns),
                "nbytes": int(payload.memory_bytes()),
            }
            self._last_chunk_ref_by_id[cid] = (ver, ref_id)
            snap_chunks[cid] = ref_id

        if not snap_chunks:
            return
        if (
            not force
            and not changed_any
            and self.static_snapshots
            and self.static_snapshots[-1]["chunks"] == snap_chunks
        ):
            self._last_static_snap_ns = int(t_ns)
            return

        if self.static_snapshots and int(self.static_snapshots[-1]["ts_ns"]) == int(t_ns):
            self.static_snapshots[-1] = {"ts_ns": int(t_ns), "chunks": snap_chunks}
        else:
            self.static_snapshots.append({"ts_ns": int(t_ns), "chunks": snap_chunks})
        self._last_static_snap_ns = int(t_ns)

        while len(self.static_snapshots) > self.max_static_revisions:
            if not self._evict_oldest_static_snapshot_locked():
                break
        while (
            sum(int(v["nbytes"]) for v in self.static_chunk_revs.values())
            > self.max_static_history_bytes
        ):
            if not self._evict_oldest_static_snapshot_locked():
                break

    def record_static_state(self, t_ns: int, spatial_map: Any, force: bool = False) -> None:
        with self._lock:
            self._record_static_state_locked(int(t_ns), spatial_map, force=force)

    def record_snapshot(self, dyn_snap, store=None, spatial_map=None) -> None:
        """Record keyframes, lifecycle states & bounded versioned canonical/static revisions."""
        if dyn_snap is None:
            return
        with self._lock:
            t_ns = int(dyn_snap.t_ref_ns)
            if self.time_min_ns is None or t_ns < self.time_min_ns:
                self.time_min_ns = t_ns
            if self.time_max_ns is None or t_ns > self.time_max_ns:
                self.time_max_ns = t_ns
            if self.history_valid_from_ns is None or (
                not self.history_truncated and t_ns < self.history_valid_from_ns
            ):
                self.history_valid_from_ns = t_ns

            for obj in dyn_snap.objects:
                oid = int(obj.obj_id)
                meta = self.object_meta.get(oid)
                if meta is None:
                    self.object_meta[oid] = {
                        "obj_id": oid,
                        "session_id": obj.session_id,
                        "source_uid": obj.source_uid,
                        "category": obj.category,
                        "deformable": bool(obj.deformable),
                        "half_extents": [float(x) for x in obj.motion.half_extents],
                        "source_mode": obj.source_mode,
                        "first_ts_ns": t_ns,
                        "last_ts_ns": t_ns,
                        "lifecycle_final": obj.lifecycle.value,
                        "visibility_final": obj.visibility.value,
                        "coverage_max": float(obj.coverage),
                        "geom_revision": 0,
                    }
                    self.trajectories[oid] = []
                    self.object_state_history[oid] = []
                else:
                    meta["last_ts_ns"] = max(int(meta["last_ts_ns"]), t_ns)
                    meta["lifecycle_final"] = obj.lifecycle.value
                    meta["visibility_final"] = obj.visibility.value
                    meta["coverage_max"] = max(float(meta["coverage_max"]), float(obj.coverage))

                sh = self.object_state_history.setdefault(oid, [])
                cur_state_entry = {
                    "ts_ns": t_ns,
                    "obs_ts_ns": int(obj.motion.obs_ts_ns),
                    "lifecycle": obj.lifecycle.value,
                    "visibility": obj.visibility.value,
                    "ownership": obj.ownership.value,
                    "coverage": float(obj.coverage),
                    "confidence": float(obj.motion.confidence),
                }
                if (
                    not sh
                    or sh[-1]["lifecycle"] != cur_state_entry["lifecycle"]
                    or sh[-1]["visibility"] != cur_state_entry["visibility"]
                    or abs(sh[-1]["confidence"] - cur_state_entry["confidence"]) > 0.01
                    or (t_ns - int(sh[-1]["ts_ns"])) >= self.min_sample_dt_ns
                ):
                    if len(sh) >= self.max_traj_per_obj:
                        sh[:] = [sh[0]] + sh[1::2]
                    sh.append(cur_state_entry)

                prev_t = self._last_sample_ns.get(oid, -1)
                if prev_t < 0 or (t_ns - prev_t) >= self.min_sample_dt_ns:
                    traj = self.trajectories[oid]
                    if len(traj) >= self.max_traj_per_obj:
                        # Compact older half by decimation 2x keeping causal endpoints bounded
                        traj[:] = traj[::2]
                    traj.append(
                        {
                            "ref_ts_ns": int(obj.motion.ref_ts_ns),
                            "obs_ts_ns": int(obj.motion.obs_ts_ns),
                            "pos": [float(x) for x in obj.motion.pos],
                            "yaw_rad": float(obj.motion.yaw_rad),
                            "R_flat": [float(x) for x in obj.motion.R_flat],
                            "vel": [float(x) for x in obj.motion.vel],
                            "yaw_rate": float(obj.motion.yaw_rate),
                            "acc": [float(x) for x in obj.motion.acc],
                            "state_kind": obj.motion.state_kind.value,
                            "pos_std_m": float(obj.motion.pos_std_m),
                            "yaw_std_rad": float(obj.motion.yaw_std_rad),
                            "confidence": float(obj.motion.confidence),
                            "lifecycle": obj.lifecycle.value,
                            "visibility": obj.visibility.value,
                            "ownership": obj.ownership.value,
                        }
                    )
                    self._last_sample_ns[oid] = t_ns

            obj_state_by_id = {int(obj.obj_id): obj for obj in dyn_snap.objects}

            # Sync observed canonical Gaussians (excluding synthetic COMPLETED points) + append immutable revisions
            if store is not None and len(store) > 0:
                real_mask = store.quality_kind != int(ObservationQuality.COMPLETED)
                if bool(real_mask.any()):
                    loc_np = store.local[real_mask].detach().cpu().numpy().astype(np.float32)
                    rgb_np = np.clip(
                        np.round(store.rgb[real_mask].detach().cpu().numpy() * 255.0), 0, 255
                    ).astype(np.uint8)
                    rad_np = store.radius[real_mask].detach().cpu().numpy().astype(np.float16)
                    nobs_np = store.n_obs[real_mask].detach().cpu().numpy().astype(np.float32)
                    conf_np = store.confidence[real_mask].detach().cpu().numpy().astype(np.float32)
                    qk_np = store.quality_kind[real_mask].detach().cpu().numpy().astype(np.uint8)
                    tns_np = store.t_seen_ns[real_mask].detach().cpu().numpy().astype(np.int64)
                    oid_np = store.obj_id[real_mask].detach().cpu().numpy().astype(np.int64)
                    for oid in np.unique(oid_np).tolist():
                        m = oid_np == oid
                        n_pts = int(np.sum(m))
                        arr_dict = {
                            "local_xyz": np.ascontiguousarray(loc_np[m]),
                            "rgb": np.ascontiguousarray(rgb_np[m]),
                            "radius": np.ascontiguousarray(rad_np[m]),
                            "n_obs": np.ascontiguousarray(nobs_np[m]),
                            "confidence": np.ascontiguousarray(conf_np[m]),
                            "quality_kind": np.ascontiguousarray(qk_np[m]),
                            "t_seen_ns": np.ascontiguousarray(tns_np[m]),
                        }
                        cur = self.canonical_geom.get(int(oid))
                        digest = _arrays_digest(arr_dict)
                        prev_digest = None if cur is None else cur.get("digest")
                        if cur is None or digest != prev_digest:
                            rev = (0 if cur is None else int(cur["revision"])) + 1
                            obj_s = obj_state_by_id.get(int(oid))
                            entry = {
                                "revision": rev,
                                "ts_ns": t_ns,
                                "n_points": n_pts,
                                "digest": digest,
                                "lifecycle": (
                                    obj_s.lifecycle.value if obj_s is not None else "ACTIVE"
                                ),
                                "visibility": (
                                    obj_s.visibility.value if obj_s is not None else "VISIBLE"
                                ),
                                "coverage": float(obj_s.coverage) if obj_s is not None else 0.0,
                                "confidence_mean": (
                                    float(np.mean(arr_dict["confidence"])) if n_pts > 0 else 0.0
                                ),
                                **arr_dict,
                            }
                            self.canonical_geom[int(oid)] = entry
                            revs = self.object_revisions.setdefault(int(oid), [])
                            revs.append(entry)
                            if len(revs) > self.max_obj_revisions_per_obj:
                                # Keep earliest + latest + evenly sampled interior revisions
                                revs[:] = [revs[0]] + revs[1:-1:2] + [revs[-1]]
                            if int(oid) in self.object_meta:
                                self.object_meta[int(oid)]["geom_revision"] = rev

            smap = spatial_map if spatial_map is not None else self._bound_spatial_map
            if smap is not None:
                self._record_static_state_locked(t_ns, smap)

            if dyn_snap.nonrigid_snapshot is not None:
                self.nonrigid_meta["keyframes_recorded"] += 1
                self.nonrigid_meta["max_points_observed"] = max(
                    self.nonrigid_meta["max_points_observed"],
                    len(dyn_snap.nonrigid_snapshot),
                )


class DynamicWorldStore:
    """Atomic SHA256-verified `.rvworld/dynamic/` persistence alongside spatial mapping static chunks."""

    def __init__(self, world_dir: str | Path) -> None:
        self.root = Path(world_dir).expanduser()
        self.dyn_dir = self.root / "dynamic"
        self.obj_dir = self.dyn_dir / "objects"
        self.obj_hist_dir = self.dyn_dir / "objects_hist"
        self.static_hist_dir = self.dyn_dir / "static_hist"
        self.wal_path = self.dyn_dir / "wal_dynamic.json"
        self.index_path = self.dyn_dir / "index.json"
        self._lock = threading.Lock()

    def save_dynamic(
        self,
        recorder: DynamicWorldRecorder,
        chunk_map=None,
        nonrigid_mgr=None,
        next_obj_id: int | None = None,
    ) -> dict[str, Any]:
        """Persist canonical rigid objects & timestamped trajectories atomically with SHA256 checksums."""
        with self._lock:
            self.dyn_dir.mkdir(parents=True, exist_ok=True)
            self.obj_dir.mkdir(parents=True, exist_ok=True)
            self.obj_hist_dir.mkdir(parents=True, exist_ok=True)
            self.static_hist_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_bytes(
                self.wal_path,
                json.dumps(
                    {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                ).encode("utf-8"),
            )

            with recorder._lock:
                obj_meta_copy = {oid: dict(m) for oid, m in recorder.object_meta.items()}
                traj_copy = {oid: list(tr) for oid, tr in recorder.trajectories.items()}
                geom_copy = {oid: dict(g) for oid, g in recorder.canonical_geom.items()}
                obj_revs_copy = {
                    oid: [dict(r) for r in revs]
                    for oid, revs in getattr(recorder, "object_revisions", {}).items()
                }
                state_hist_copy = {
                    oid: [dict(s) for s in sh]
                    for oid, sh in getattr(recorder, "object_state_history", {}).items()
                }
                st_snaps_copy = [
                    {"ts_ns": int(s["ts_ns"]), "chunks": dict(s["chunks"])}
                    for s in getattr(recorder, "static_snapshots", [])
                ]
                st_revs_copy = {
                    k: dict(v) for k, v in getattr(recorder, "static_chunk_revs", {}).items()
                }
                t_min = recorder.time_min_ns
                t_max = recorder.time_max_ns
                hist_valid_from = getattr(recorder, "history_valid_from_ns", None)
                hist_truncated = bool(getattr(recorder, "history_truncated", False))
                nr_meta = dict(recorder.nonrigid_meta)

            # Save per-object final canonical geometry files AND versioned history files
            obj_files: dict[str, dict[str, Any]] = {}
            obj_hist_files: dict[str, list[dict[str, Any]]] = {}
            total_obj_pts = 0
            for oid in sorted(obj_meta_copy.keys()):
                g = geom_copy.get(oid)
                final_rev = None
                final_sha = None
                final_rel = None
                if g is not None and g["n_points"] > 0:
                    arrays = {
                        "local_xyz": g["local_xyz"].astype(np.float32),
                        "rgb": g["rgb"].astype(np.uint8),
                        "radius": g["radius"].astype(np.float16),
                        "n_obs": g["n_obs"].astype(np.float32),
                        "confidence": g["confidence"].astype(np.float32),
                        "quality_kind": g["quality_kind"].astype(np.uint8),
                        "t_seen_ns": g["t_seen_ns"].astype(np.int64),
                    }
                    sha = _arrays_digest(arrays)
                    rel = f"objects/obj_{oid}.npz"
                    _atomic_write_npz(
                        self.dyn_dir / rel,
                        **arrays,
                        sha256=np.array(sha),
                        revision=np.array(int(g["revision"])),
                    )
                    obj_files[str(oid)] = {
                        "path": rel,
                        "n_points": int(g["n_points"]),
                        "revision": int(g["revision"]),
                        "sha256": sha,
                    }
                    total_obj_pts += int(g["n_points"])
                    final_rev = int(g["revision"])
                    final_sha = sha
                    final_rel = rel

                revs = obj_revs_copy.get(oid, [])
                if not revs and g is not None and g["n_points"] > 0:
                    revs = [g]
                hist_list: list[dict[str, Any]] = []
                for rv_entry in revs:
                    r_num = int(rv_entry["revision"])
                    if r_num == final_rev and final_rel is not None and final_sha is not None:
                        hist_list.append(
                            {
                                "revision": r_num,
                                "ts_ns": int(rv_entry["ts_ns"]),
                                "path": final_rel,
                                "n_points": int(rv_entry["n_points"]),
                                "sha256": final_sha,
                                "lifecycle": str(rv_entry.get("lifecycle", "ACTIVE")),
                                "visibility": str(rv_entry.get("visibility", "VISIBLE")),
                                "coverage": float(rv_entry.get("coverage", 0.0)),
                                "confidence_mean": float(rv_entry.get("confidence_mean", 1.0)),
                            }
                        )
                        continue
                    r_arrays = {
                        "local_xyz": rv_entry["local_xyz"].astype(np.float32),
                        "rgb": rv_entry["rgb"].astype(np.uint8),
                        "radius": rv_entry["radius"].astype(np.float16),
                        "n_obs": rv_entry["n_obs"].astype(np.float32),
                        "confidence": rv_entry["confidence"].astype(np.float32),
                        "quality_kind": rv_entry["quality_kind"].astype(np.uint8),
                        "t_seen_ns": rv_entry["t_seen_ns"].astype(np.int64),
                    }
                    r_sha = _arrays_digest(r_arrays)
                    r_rel = f"objects_hist/obj_{oid}_r{r_num}.npz"
                    _atomic_write_npz(
                        self.dyn_dir / r_rel,
                        **r_arrays,
                        sha256=np.array(r_sha),
                        revision=np.array(r_num),
                    )
                    hist_list.append(
                        {
                            "revision": r_num,
                            "ts_ns": int(rv_entry["ts_ns"]),
                            "path": r_rel,
                            "n_points": int(rv_entry["n_points"]),
                            "sha256": r_sha,
                            "lifecycle": str(rv_entry.get("lifecycle", "ACTIVE")),
                            "visibility": str(rv_entry.get("visibility", "VISIBLE")),
                            "coverage": float(rv_entry.get("coverage", 0.0)),
                            "confidence_mean": float(rv_entry.get("confidence_mean", 1.0)),
                        }
                    )
                if hist_list:
                    obj_hist_files[str(oid)] = hist_list

            # Persist static causal chunk revisions referenced by static snapshots
            static_chunk_hist_meta: dict[str, dict[str, Any]] = {}
            referenced_refs = set()
            for snap_item in st_snaps_copy:
                referenced_refs.update(snap_item["chunks"].values())
            for ref_id in sorted(referenced_refs):
                rv_item = st_revs_copy.get(ref_id)
                if rv_item is None or rv_item.get("payload") is None:
                    continue
                p = rv_item["payload"]
                c_arrays = {
                    "local_xyz": p.local_xyz.astype(np.float32),
                    "rgb": p.rgb.astype(np.uint8),
                    "radius": p.radius.astype(np.float16),
                    "q": p.q.astype(np.float16),
                    "n_obs": p.n_obs.astype(np.float32),
                    "t_seen": p.t_seen.astype(np.float64),
                    "farflag": p.farflag.astype(bool),
                    "quality_kind": p.quality_kind.astype(np.uint8),
                    "confidence": p.confidence.astype(np.float32),
                }
                c_sha = _arrays_digest(c_arrays)
                c_rel = f"static_hist/{ref_id}.npz"
                _atomic_write_npz(
                    self.dyn_dir / c_rel,
                    **c_arrays,
                    origin=np.asarray(rv_item["origin"], dtype=np.float64),
                    version=np.array(int(rv_item["version"]), dtype=np.int64),
                    sha256=np.array(c_sha),
                )
                static_chunk_hist_meta[ref_id] = {
                    "path": c_rel,
                    "chunk_id": str(rv_item["chunk_id"]),
                    "version": int(rv_item["version"]),
                    "origin": [float(x) for x in rv_item["origin"]],
                    "n_points": int(len(p)),
                    "ts_ns": int(rv_item["ts_ns"]),
                    "sha256": c_sha,
                }

            # Pack all trajectories into one contiguous compressed/atomic numpy bundle
            t_oids, t_ref_ns, t_obs_ns, t_pos, t_yaw, t_R, t_vel, t_w, t_acc, t_std, t_conf = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            t_state, t_life, t_vis = [], [], []
            for oid in sorted(traj_copy.keys()):
                for row in traj_copy[oid]:
                    t_oids.append(int(oid))
                    t_ref_ns.append(int(row["ref_ts_ns"]))
                    t_obs_ns.append(int(row["obs_ts_ns"]))
                    t_pos.append(row["pos"])
                    t_yaw.append(float(row["yaw_rad"]))
                    t_R.append(row["R_flat"])
                    t_vel.append(row["vel"])
                    t_w.append(float(row["yaw_rate"]))
                    t_acc.append(row["acc"])
                    t_std.append(float(row["pos_std_m"]))
                    t_conf.append(float(row["confidence"]))
                    t_state.append(str(row["state_kind"]))
                    t_life.append(str(row["lifecycle"]))
                    t_vis.append(str(row["visibility"]))

            n_tr = len(t_oids)
            traj_arrays = {
                "obj_id": np.asarray(t_oids, dtype=np.int64),
                "ref_ts_ns": np.asarray(t_ref_ns, dtype=np.int64),
                "obs_ts_ns": np.asarray(t_obs_ns, dtype=np.int64),
                "pos": np.asarray(t_pos, dtype=np.float64).reshape(n_tr, 3),
                "yaw_rad": np.asarray(t_yaw, dtype=np.float64),
                "R_flat": np.asarray(t_R, dtype=np.float32).reshape(n_tr, 9),
                "vel": np.asarray(t_vel, dtype=np.float32).reshape(n_tr, 3),
                "yaw_rate": np.asarray(t_w, dtype=np.float32),
                "acc": np.asarray(t_acc, dtype=np.float32).reshape(n_tr, 3),
                "pos_std_m": np.asarray(t_std, dtype=np.float32),
                "confidence": np.asarray(t_conf, dtype=np.float32),
                "state_kind": np.asarray(t_state, dtype="<U16"),
                "lifecycle": np.asarray(t_life, dtype="<U16"),
                "visibility": np.asarray(t_vis, dtype="<U20"),
            }
            traj_sha = _arrays_digest(traj_arrays)
            _atomic_write_npz(
                self.dyn_dir / "trajectories.npz", **traj_arrays, sha256=np.array(traj_sha)
            )

            # Save final short-horizon transient tail (optional, empty arrays if none)
            if nonrigid_mgr is not None and len(nonrigid_mgr) > 0:
                nr_arrays = {
                    "xyz": nonrigid_mgr.xyz.detach().cpu().numpy().astype(np.float32),
                    "rgb": np.clip(
                        np.round(nonrigid_mgr.rgb.detach().cpu().numpy() * 255.0), 0, 255
                    ).astype(np.uint8),
                    "radius": nonrigid_mgr.radius.detach().cpu().numpy().astype(np.float16),
                    "t_obs_ns": nonrigid_mgr.t_obs_ns.detach().cpu().numpy().astype(np.int64),
                    "obj_id": nonrigid_mgr.obj_id.detach().cpu().numpy().astype(np.int64),
                }
            else:
                nr_arrays = {
                    "xyz": np.zeros((0, 3), dtype=np.float32),
                    "rgb": np.zeros((0, 3), dtype=np.uint8),
                    "radius": np.zeros((0,), dtype=np.float16),
                    "t_obs_ns": np.zeros((0,), dtype=np.int64),
                    "obj_id": np.zeros((0,), dtype=np.int64),
                }
            nr_sha = _arrays_digest(nr_arrays)
            _atomic_write_npz(self.dyn_dir / "transient.npz", **nr_arrays, sha256=np.array(nr_sha))

            max_oid = max(obj_meta_copy.keys(), default=0)
            resolved_next_oid = max(
                max_oid + 1, int(next_obj_id) if next_obj_id is not None else (max_oid + 1)
            )

            supports_hist = bool(obj_hist_files or (st_snaps_copy and static_chunk_hist_meta))
            body = {
                "dynamic_format_version": DYNAMIC_FORMAT_VERSION,
                "world_ref": chunk_map.world_ref.to_dict() if chunk_map is not None else {},
                "time_min_ns": int(t_min) if t_min is not None else 0,
                "time_max_ns": int(t_max) if t_max is not None else 0,
                "history_valid_from_ns": (
                    int(hist_valid_from)
                    if hist_valid_from is not None
                    else (int(t_min) if t_min is not None else 0)
                ),
                "history_truncated": hist_truncated,
                "supports_causal_historical_scene": supports_hist,
                "next_obj_id": resolved_next_oid,
                "object_count": len(obj_meta_copy),
                "trajectory_samples": n_tr,
                "canonical_points_total": total_obj_pts,
                "objects": {str(k): v for k, v in sorted(obj_meta_copy.items())},
                "object_files": obj_files,
                "object_history_files": obj_hist_files,
                "object_state_history": {str(k): v for k, v in sorted(state_hist_copy.items())},
                "static_history": {
                    "snapshots": [
                        {"ts_ns": int(s["ts_ns"]), "chunks": s["chunks"]}
                        for s in st_snaps_copy
                        if all(r in static_chunk_hist_meta for r in s["chunks"].values())
                    ],
                    "chunk_revs": static_chunk_hist_meta,
                },
                "trajectories_file": {
                    "path": "trajectories.npz",
                    "sha256": traj_sha,
                    "count": n_tr,
                },
                "transient_file": {
                    "path": "transient.npz",
                    "sha256": nr_sha,
                    "count": int(len(nr_arrays["xyz"])),
                },
                "nonrigid_meta": nr_meta,
            }
            canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
            env = {"body": body, "index_sha256": hashlib.sha256(canonical).hexdigest()}
            _atomic_write_bytes(self.index_path, json.dumps(env, indent=2).encode("utf-8"))
            self.wal_path.unlink(missing_ok=True)
            return {
                "dynamic_format_version": DYNAMIC_FORMAT_VERSION,
                "index_path": "dynamic/index.json",
                "object_count": len(obj_meta_copy),
                "trajectory_samples": n_tr,
                "canonical_points_total": total_obj_pts,
                "next_obj_id": resolved_next_oid,
                "time_min_ns": body["time_min_ns"],
                "time_max_ns": body["time_max_ns"],
            }


class DynamicWorldReader:
    """Backward-compatible, integrity-verified `.rvworld` 4D reader with causal/offline separation & export."""

    def __init__(self, world_dir: str | Path, verify_checksums: bool = True) -> None:
        self.root = Path(world_dir).expanduser()
        self.store = PersistentWorldStore(self.root)
        self.dyn_dir = self.root / "dynamic"
        self.index_path = self.dyn_dir / "index.json"
        self.static_map = self.store.load_world(
            load_payloads=False, verify_checksums=verify_checksums
        )
        self.has_dynamic = self.index_path.exists()
        self.index_body: dict[str, Any] = {}
        self._traj: dict[str, np.ndarray] | None = None
        if self.has_dynamic:
            self.verify_integrity(verify_checksums=verify_checksums)

    def _read_index(self) -> dict[str, Any]:
        try:
            doc = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CorruptDynamicRecordError(f"unparseable dynamic index: {exc}") from exc
        if not isinstance(doc, dict) or "body" not in doc or "index_sha256" not in doc:
            raise CorruptDynamicRecordError("malformed dynamic index envelope")
        canonical = json.dumps(doc["body"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        actual = hashlib.sha256(canonical).hexdigest()
        if actual != doc["index_sha256"]:
            raise CorruptDynamicRecordError(
                f"dynamic index checksum mismatch ({actual[:12]} != {doc['index_sha256'][:12]})"
            )
        return doc["body"]

    def _verify_npz(
        self, path: Path, expected_sha: str, keys: tuple[str, ...]
    ) -> dict[str, np.ndarray]:
        if not path.exists():
            raise CorruptDynamicRecordError(f"missing dynamic record file {path}")
        try:
            with np.load(path, allow_pickle=False) as z:
                arrs = {k: np.array(z[k], copy=True) for k in keys}
                file_sha = str(z["sha256"].item()) if "sha256" in z else ""
        except Exception as exc:
            raise CorruptDynamicRecordError(f"corrupt dynamic npz {path}: {exc}") from exc
        actual = _arrays_digest(arrs)
        if file_sha and actual != file_sha:
            raise CorruptDynamicRecordError(f"internal sha256 mismatch in {path.name}")
        if expected_sha and actual != expected_sha:
            raise CorruptDynamicRecordError(f"index sha256 mismatch in {path.name}")
        return arrs

    def verify_integrity(self, verify_checksums: bool = True) -> dict[str, Any]:
        if not self.has_dynamic:
            return {"has_dynamic": False, "verified_objects": 0, "verified_trajectories": 0}
        body = self._read_index()
        self.index_body = body

        tf = body["trajectories_file"]
        t_keys = (
            "obj_id",
            "ref_ts_ns",
            "obs_ts_ns",
            "pos",
            "yaw_rad",
            "R_flat",
            "vel",
            "yaw_rate",
            "acc",
            "pos_std_m",
            "confidence",
            "state_kind",
            "lifecycle",
            "visibility",
        )
        self._traj = self._verify_npz(
            self.dyn_dir / tf["path"], tf["sha256"] if verify_checksums else "", t_keys
        )

        nrf = body.get("transient_file")
        if nrf:
            self._verify_npz(
                self.dyn_dir / nrf["path"],
                nrf["sha256"] if verify_checksums else "",
                ("xyz", "rgb", "radius", "t_obs_ns", "obj_id"),
            )

        verified_objs = 0
        for _oid, info in body.get("object_files", {}).items():
            o_keys = (
                "local_xyz",
                "rgb",
                "radius",
                "n_obs",
                "confidence",
                "quality_kind",
                "t_seen_ns",
            )
            arrs = self._verify_npz(
                self.dyn_dir / info["path"], info["sha256"] if verify_checksums else "", o_keys
            )
            if len(arrs["local_xyz"]) != int(info["n_points"]):
                raise CorruptDynamicRecordError(f"object point count mismatch in {info['path']}")
            verified_objs += 1

        verified_obj_revs = 0
        for _oid, revs in body.get("object_history_files", {}).items():
            o_keys = (
                "local_xyz",
                "rgb",
                "radius",
                "n_obs",
                "confidence",
                "quality_kind",
                "t_seen_ns",
            )
            for rv_info in revs:
                arrs = self._verify_npz(
                    self.dyn_dir / rv_info["path"],
                    rv_info["sha256"] if verify_checksums else "",
                    o_keys,
                )
                if len(arrs["local_xyz"]) != int(rv_info["n_points"]):
                    raise CorruptDynamicRecordError(
                        f"object revision count mismatch in {rv_info['path']}"
                    )
                verified_obj_revs += 1

        verified_static_revs = 0
        st_hist = body.get("static_history") or {}
        s_keys = (
            "local_xyz",
            "rgb",
            "radius",
            "q",
            "n_obs",
            "t_seen",
            "farflag",
            "quality_kind",
            "confidence",
        )
        for _ref_id, s_info in st_hist.get("chunk_revs", {}).items():
            arrs = self._verify_npz(
                self.dyn_dir / s_info["path"],
                s_info["sha256"] if verify_checksums else "",
                s_keys,
            )
            if len(arrs["local_xyz"]) != int(s_info["n_points"]):
                raise CorruptDynamicRecordError(
                    f"static revision count mismatch in {s_info['path']}"
                )
            verified_static_revs += 1

        return {
            "has_dynamic": True,
            "verified_objects": verified_objs,
            "verified_trajectories": int(len(self._traj["obj_id"])),
            "verified_object_revisions": verified_obj_revs,
            "verified_static_revisions": verified_static_revs,
            "supports_causal_historical_scene": self.supports_causal_historical_scene,
        }

    @property
    def supports_causal_historical_scene(self) -> bool:
        if not self.has_dynamic:
            return False
        if bool(self.index_body.get("supports_causal_historical_scene", False)):
            return True
        return bool(
            self.index_body.get("object_history_files")
            or (self.index_body.get("static_history") or {}).get("snapshots")
        )

    def historical_capability(self) -> dict[str, Any]:
        return {
            "has_dynamic": bool(self.has_dynamic),
            "dynamic_format_version": (
                int(self.index_body.get("dynamic_format_version", 0)) if self.has_dynamic else 0
            ),
            "supports_causal_historical_scene": self.supports_causal_historical_scene,
            "history_valid_from_ns": (
                int(self.index_body.get("history_valid_from_ns", 0)) if self.has_dynamic else 0
            ),
            "history_truncated": (
                bool(self.index_body.get("history_truncated", False)) if self.has_dynamic else False
            ),
            "time_min_ns": int(self.index_body.get("time_min_ns", 0)) if self.has_dynamic else 0,
            "time_max_ns": int(self.index_body.get("time_max_ns", 0)) if self.has_dynamic else 0,
        }

    def load_object_geometry(
        self,
        obj_id: int,
        t_ns: int | None = None,
        causal: bool = True,
    ) -> dict[str, np.ndarray] | None:
        if not self.has_dynamic:
            return None
        o_keys = ("local_xyz", "rgb", "radius", "n_obs", "confidence", "quality_kind", "t_seen_ns")
        if t_ns is not None and causal:
            q_ns = int(t_ns)
            hist_list = self.index_body.get("object_history_files", {}).get(str(int(obj_id)))
            if not hist_list:
                t_max = int(self.index_body.get("time_max_ns", 0))
                if not self.supports_causal_historical_scene and q_ns < t_max:
                    raise CausalHistoryUnavailableError(
                        f"legacy dynamic world lacks causal object history for t_ns={q_ns} < time_max_ns={t_max}"
                    )
                info = self.index_body.get("object_files", {}).get(str(int(obj_id)))
                if info is None:
                    return None
                arrs = self._verify_npz(self.dyn_dir / info["path"], info["sha256"], o_keys)
            else:
                eligible = [r for r in hist_list if int(r["ts_ns"]) <= q_ns]
                if not eligible:
                    return None
                chosen = max(eligible, key=lambda r: (int(r["ts_ns"]), int(r["revision"])))
                arrs = self._verify_npz(self.dyn_dir / chosen["path"], chosen["sha256"], o_keys)
            keep = arrs["t_seen_ns"] <= q_ns
            if not bool(np.all(keep)):
                arrs = {k: np.ascontiguousarray(v[keep]) for k, v in arrs.items()}
            return arrs

        info = self.index_body.get("object_files", {}).get(str(int(obj_id)))
        if info is None:
            return None
        return self._verify_npz(self.dyn_dir / info["path"], info["sha256"], o_keys)

    def continuation_seed(self) -> dict[str, Any]:
        if not self.has_dynamic:
            return {"next_obj_id": 1, "objects": {}}
        return {
            "next_obj_id": int(self.index_body.get("next_obj_id", 1)),
            "objects": dict(self.index_body.get("objects", {})),
        }

    def query_at(
        self,
        t_ns: int,
        causal: bool = True,
        allow_offline_interp: bool = False,
        max_prediction_s: float = 0.5,
    ) -> dict[str, Any]:
        """Query dynamic scene objects at `t_ns`.

        Strictly enforces `obs_ts_ns <= t_ns` when `causal=True`.
        Offline interpolation across future frames requires `causal=False, allow_offline_interp=True`
        and returns explicitly tagged `mode='offline_interpolated'`.
        """
        q_ns = int(t_ns)
        if causal and allow_offline_interp:
            raise ValueError("allow_offline_interp=True cannot be combined with causal=True")
        mode = (
            "causal_online_replay"
            if causal
            else ("offline_interpolated" if allow_offline_interp else "causal_online_replay")
        )

        if not self.has_dynamic or self._traj is None or len(self._traj["obj_id"]) == 0:
            return {"t_ns": q_ns, "causal": bool(causal), "mode": mode, "objects": {}}

        tr = self._traj
        oids_all = tr["obj_id"]
        obs_all = tr["obs_ts_ns"]
        ref_all = tr["ref_ts_ns"]
        out_objs: dict[int, dict[str, Any]] = {}

        for oid_i in np.unique(oids_all).tolist():
            m = oids_all == oid_i
            if causal or not allow_offline_interp:
                # Strict causal boundary: only observations recorded on or before q_ns!
                mc = m & (obs_all <= q_ns) & (ref_all <= q_ns)
                if not np.any(mc):
                    continue
                idx_cand = np.nonzero(mc)[0]
                best = idx_cand[int(np.argmax(ref_all[idx_cand]))]
                dt = (q_ns - int(ref_all[best])) / 1e9
                if dt < 0.0:
                    continue
                if dt > max_prediction_s:
                    # Exceeded causal horizon: report expired/unrendered
                    continue
                p0 = tr["pos"][best].astype(np.float64)
                v0 = tr["vel"][best].astype(np.float64)
                w0 = float(tr["yaw_rate"][best])
                R0 = tr["R_flat"][best].reshape(3, 3)
                pos = (p0 + v0 * dt).astype(np.float32)
                yaw = wrap_angle_rad(float(tr["yaw_rad"][best]) + w0 * dt)
                R = (yaw_to_rot_np(w0 * dt) @ R0).astype(np.float32)
                obs_t = int(obs_all[best])
            else:
                # Explicit offline interpolation across both past & future samples in saved record
                idx_all = np.nonzero(m)[0]
                ts_s = ref_all[idx_all]
                ord_i = np.argsort(ts_s)
                idx_all = idx_all[ord_i]
                ts_s = ts_s[ord_i]
                if q_ns < ts_s[0] or q_ns > ts_s[-1]:
                    continue
                k_hi = int(np.searchsorted(ts_s, q_ns, side="right"))
                if k_hi == 0:
                    i0 = i1 = idx_all[0]
                    alpha = 0.0
                elif k_hi >= len(ts_s):
                    i0 = i1 = idx_all[-1]
                    alpha = 0.0
                else:
                    i0, i1 = idx_all[k_hi - 1], idx_all[k_hi]
                    span = max(1, int(ref_all[i1] - ref_all[i0]))
                    alpha = float(q_ns - ref_all[i0]) / float(span)
                pos = ((1.0 - alpha) * tr["pos"][i0] + alpha * tr["pos"][i1]).astype(np.float32)
                dy = wrap_angle_rad(float(tr["yaw_rad"][i1]) - float(tr["yaw_rad"][i0]))
                yaw = wrap_angle_rad(float(tr["yaw_rad"][i0]) + alpha * dy)
                R = yaw_to_rot_np(yaw)
                v0 = ((1.0 - alpha) * tr["vel"][i0] + alpha * tr["vel"][i1]).astype(np.float32)
                obs_t = int(obs_all[i0])

            om = self.index_body.get("objects", {}).get(str(oid_i), {})
            out_objs[int(oid_i)] = {
                "obj_id": int(oid_i),
                "category": om.get("category", "UNKNOWN"),
                "pos": pos,
                "R": R,
                "yaw_rad": float(yaw),
                "vel": v0 if isinstance(v0, np.ndarray) else np.asarray(v0, dtype=np.float32),
                "obs_ts_ns": obs_t,
                "query_ts_ns": q_ns,
                "causal": bool(causal),
            }

        return {"t_ns": q_ns, "causal": bool(causal), "mode": mode, "objects": out_objs}

    def _causal_object_state_at(self, obj_id: int, q_ns: int) -> dict[str, Any]:
        hist = self.index_body.get("object_state_history", {}).get(str(int(obj_id)), [])
        eligible = [row for row in hist if int(row["ts_ns"]) <= q_ns]
        if eligible:
            return dict(max(eligible, key=lambda r: int(r["ts_ns"])))
        om = self.index_body.get("objects", {}).get(str(int(obj_id)), {})
        return {
            "ts_ns": q_ns,
            "lifecycle": om.get("lifecycle_final", "UNKNOWN"),
            "visibility": om.get("visibility_final", "VISIBLE"),
            "coverage": float(om.get("coverage_max", 0.0)),
        }

    def _causal_static_chunks_at(
        self, q_ns: int
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        from kineticworld.mapping.spatial.coords import local_to_world_np

        st_hist = self.index_body.get("static_history") or {}
        snaps = st_hist.get("snapshots") or []
        crevs = st_hist.get("chunk_revs") or {}
        eligible = [s for s in snaps if int(s["ts_ns"]) <= q_ns]
        if not eligible:
            return []
        chosen = max(eligible, key=lambda s: int(s["ts_ns"]))
        s_keys = (
            "local_xyz",
            "rgb",
            "radius",
            "q",
            "n_obs",
            "t_seen",
            "farflag",
            "quality_kind",
            "confidence",
        )
        q_s_bound = float(q_ns) / 1e9 + 1e-6
        parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for _cid, ref_id in sorted(chosen["chunks"].items()):
            info = crevs.get(ref_id)
            if info is None or int(info.get("n_points", 0)) == 0:
                continue
            arrs = self._verify_npz(self.dyn_dir / info["path"], info["sha256"], s_keys)
            # If snapshot was committed strictly <= q_ns, retain all its points up to q_s_bound
            keep = arrs["t_seen"] <= q_s_bound
            if not bool(np.any(keep)):
                continue
            loc = arrs["local_xyz"][keep]
            rgb = arrs["rgb"][keep]
            rad = arrs["radius"][keep]
            w = local_to_world_np(
                loc, np.asarray(info["origin"], dtype=np.float64), out_dtype=np.float32
            )
            parts.append((w, rgb, rad))
        return parts

    def reconstruct_scene_at(
        self,
        t_ns: int,
        mode: str = "causal_recorded",
        max_prediction_s: float = 0.5,
    ) -> dict[str, Any]:
        """Reconstruct 4D static+dynamic scene with explicit distinction across replay modes."""
        from kineticworld.mapping.spatial.coords import local_to_world_np
        from kineticworld.mapping.spatial.persistence import ChunkMetadata

        valid_modes = (
            "causal_recorded",
            "causal_predicted",
            "offline_future",
            "retrospective_final",
        )
        if mode not in valid_modes:
            raise ValueError(
                f"unsupported reconstruction mode {mode!r}; expected one of {valid_modes}"
            )
        if not self.has_dynamic:
            raise CausalHistoryUnavailableError("static-only world has no dynamic history")

        q_ns = (
            int(self.index_body.get("time_max_ns", 0))
            if mode == "retrospective_final"
            else int(t_ns)
        )
        t_max = int(self.index_body.get("time_max_ns", 0))

        if mode in ("causal_recorded", "causal_predicted"):
            if not self.supports_causal_historical_scene:
                raise CausalHistoryUnavailableError(
                    "causal historical scene reconstruction is unavailable for legacy world format without temporal revisions"
                )
            valid_from = int(self.index_body.get("history_valid_from_ns", 0))
            if q_ns < valid_from and q_ns < t_max:
                raise CausalHistoryUnavailableError(
                    f"requested timestamp {q_ns} precedes retained causal history boundary {valid_from}"
                )

            q = self.query_at(
                q_ns,
                causal=True,
                max_prediction_s=(0.0 if mode == "causal_recorded" else max_prediction_s),
            )
            if mode == "causal_recorded":
                # Keep only objects whose committed reference state timestamp equals or precedes q_ns cleanly without forward extrap
                q_objs = {
                    oid: st for oid, st in q["objects"].items() if int(st["obs_ts_ns"]) <= q_ns
                }
            else:
                q_objs = q["objects"]

            static_parts = self._causal_static_chunks_at(q_ns)
            dyn_objs: dict[int, dict[str, Any]] = {}
            for oid, st in q_objs.items():
                g = self.load_object_geometry(oid, t_ns=q_ns, causal=True)
                if g is None or len(g["local_xyz"]) == 0:
                    continue
                hist_st = self._causal_object_state_at(oid, q_ns)
                w_xyz = (g["local_xyz"] @ st["R"].T + st["pos"][None, :]).astype(np.float32)
                dyn_objs[oid] = {
                    **st,
                    "world_xyz": w_xyz,
                    "local_xyz": g["local_xyz"],
                    "rgb": g["rgb"],
                    "radius": g["radius"],
                    "confidence": g["confidence"],
                    "t_seen_ns": g["t_seen_ns"],
                    "lifecycle": hist_st.get("lifecycle", "ACTIVE"),
                    "visibility": hist_st.get("visibility", "VISIBLE"),
                    "coverage": float(hist_st.get("coverage", 0.0)),
                }
            return {
                "t_ns": q_ns,
                "mode": mode,
                "causal": True,
                "static_parts": static_parts,
                "objects": dyn_objs,
                "static_points": int(sum(len(p[0]) for p in static_parts)),
                "dynamic_points": int(sum(len(v["world_xyz"]) for v in dyn_objs.values())),
            }

        # Explicit non-causal offline / retrospective modes
        m_body = self.store.read_manifest()
        static_meta = [ChunkMetadata.from_dict(v) for v in m_body.get("chunks", {}).values()]
        static_parts = []
        for meta in static_meta:
            if meta.n_points == 0:
                continue
            p = self.store.read_chunk(meta.key, expected_sha256=meta.sha256)
            w = local_to_world_np(
                p.local_xyz, np.asarray(meta.origin, dtype=np.float64), out_dtype=np.float32
            )
            static_parts.append((w, p.rgb, p.radius))

        allow_interp = mode == "offline_future"
        q = self.query_at(
            q_ns, causal=False, allow_offline_interp=allow_interp, max_prediction_s=max_prediction_s
        )
        dyn_objs = {}
        for oid, st in q["objects"].items():
            g = self.load_object_geometry(oid, t_ns=None, causal=False)
            if g is None or len(g["local_xyz"]) == 0:
                continue
            om = self.index_body.get("objects", {}).get(str(int(oid)), {})
            w_xyz = (g["local_xyz"] @ st["R"].T + st["pos"][None, :]).astype(np.float32)
            dyn_objs[oid] = {
                **st,
                "world_xyz": w_xyz,
                "local_xyz": g["local_xyz"],
                "rgb": g["rgb"],
                "radius": g["radius"],
                "confidence": g["confidence"],
                "t_seen_ns": g["t_seen_ns"],
                "lifecycle": om.get("lifecycle_final", "ACTIVE"),
                "visibility": om.get("visibility_final", "VISIBLE"),
                "coverage": float(om.get("coverage_max", 0.0)),
            }
        return {
            "t_ns": q_ns,
            "mode": mode,
            "causal": False,
            "static_parts": static_parts,
            "objects": dyn_objs,
            "static_points": int(sum(len(p[0]) for p in static_parts)),
            "dynamic_points": int(sum(len(v["world_xyz"]) for v in dyn_objs.values())),
        }

    def export_ply(
        self,
        out_ply: str | Path,
        mode: str = "composed",
        t_ns: int | None = None,
        obj_id: int | None = None,
        causal: bool = True,
        opacity: float = 0.95,
        reconstruction_mode: str | None = None,
    ) -> dict[str, Any]:
        """Export `static_only`, single canonical `object`, or `composed` 4D scene at `t_ns` to binary `.ply`."""
        from kineticworld.mapping.spatial.coords import local_to_world_np
        from kineticworld.mapping.spatial.persistence import ChunkMetadata

        if mode not in ("composed", "static_only", "object"):
            raise ValueError(f"unsupported export mode {mode!r}")
        if mode == "object" and obj_id is None:
            raise ValueError("obj_id is required when mode='object'")
        if mode == "composed" and t_ns is None:
            t_ns = int(self.index_body.get("time_max_ns", 0))

        # Collect chunks & object geometries cleanly
        static_meta = []
        static_parts_preloaded: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
        dyn_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        resolved_rec_mode = reconstruction_mode

        if mode == "object":
            g = self.load_object_geometry(int(obj_id), t_ns=t_ns, causal=causal)
            if g is not None and len(g["local_xyz"]) > 0:
                dyn_parts.append((g["local_xyz"], g["rgb"], g["radius"]))
        elif mode == "static_only":
            if (
                t_ns is not None
                and causal
                and self.has_dynamic
                and self.supports_causal_historical_scene
            ):
                static_parts_preloaded = self._causal_static_chunks_at(int(t_ns))
                resolved_rec_mode = resolved_rec_mode or "causal_recorded"
            elif (
                t_ns is not None
                and causal
                and self.has_dynamic
                and int(t_ns) < int(self.index_body.get("time_max_ns", 0))
            ):
                raise CausalHistoryUnavailableError(
                    "causal historical static scene unavailable on legacy world"
                )
            else:
                m_body = self.store.read_manifest()
                static_meta = [
                    ChunkMetadata.from_dict(v) for v in m_body.get("chunks", {}).values()
                ]
        elif mode == "composed":
            t_max = int(self.index_body.get("time_max_ns", 0))
            if self.has_dynamic:
                if resolved_rec_mode is None:
                    if not causal:
                        resolved_rec_mode = "offline_future"
                    elif int(t_ns) < t_max and not self.supports_causal_historical_scene:
                        raise CausalHistoryUnavailableError(
                            "causal historical scene unavailable on legacy world"
                        )
                    elif self.supports_causal_historical_scene and (
                        (self.index_body.get("static_history") or {}).get("snapshots")
                    ):
                        resolved_rec_mode = "causal_predicted"
                    else:
                        resolved_rec_mode = (
                            "causal_predicted"
                            if self.supports_causal_historical_scene
                            else "retrospective_final"
                        )
                if resolved_rec_mode in ("causal_recorded", "causal_predicted"):
                    rec_scene = self.reconstruct_scene_at(int(t_ns), mode=resolved_rec_mode)
                    if rec_scene["static_parts"]:
                        static_parts_preloaded = rec_scene["static_parts"]
                    else:
                        m_body = self.store.read_manifest()
                        static_meta = [
                            ChunkMetadata.from_dict(v) for v in m_body.get("chunks", {}).values()
                        ]
                    for obj_d in rec_scene["objects"].values():
                        dyn_parts.append((obj_d["world_xyz"], obj_d["rgb"], obj_d["radius"]))
                else:
                    rec_scene = self.reconstruct_scene_at(int(t_ns), mode=resolved_rec_mode)
                    static_parts_preloaded = rec_scene["static_parts"]
                    for obj_d in rec_scene["objects"].values():
                        dyn_parts.append((obj_d["world_xyz"], obj_d["rgb"], obj_d["radius"]))
            else:
                m_body = self.store.read_manifest()
                static_meta = [
                    ChunkMetadata.from_dict(v) for v in m_body.get("chunks", {}).values()
                ]

        static_pts = (
            sum(len(x[0]) for x in static_parts_preloaded)
            if static_parts_preloaded is not None
            else sum(m.n_points for m in static_meta)
        )
        total_pts = static_pts + sum(len(x[0]) for x in dyn_parts)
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

        def _write_batch(fh, xyz_b: np.ndarray, rgb_b: np.ndarray, rad_b: np.ndarray) -> None:
            n = len(xyz_b)
            if n == 0:
                return
            buf = np.zeros(n, dtype=dtype)
            buf["x"], buf["y"], buf["z"] = xyz_b[:, 0], xyz_b[:, 1], xyz_b[:, 2]
            col = (rgb_b.astype(np.float32) / 255.0 - 0.5) / SH_C0
            buf["f_dc_0"], buf["f_dc_1"], buf["f_dc_2"] = col[:, 0], col[:, 1], col[:, 2]
            buf["opacity"] = op_logit
            sc = np.log(np.clip(rad_b.astype(np.float32), 1e-3, None))
            buf["scale_0"] = buf["scale_1"] = buf["scale_2"] = sc
            buf["rot_0"] = 1.0
            buf.tofile(fh)

        try:
            with open(tmp_path, "wb") as fh:
                fh.write(header)
                if static_parts_preloaded is not None:
                    for wx, wc, wr in static_parts_preloaded:
                        _write_batch(fh, wx, wc, wr)
                else:
                    for meta in static_meta:
                        if meta.n_points == 0:
                            continue
                        p = self.store.read_chunk(meta.key, expected_sha256=meta.sha256)
                        w = local_to_world_np(
                            p.local_xyz,
                            np.asarray(meta.origin, dtype=np.float64),
                            out_dtype=np.float32,
                        )
                        _write_batch(fh, w, p.rgb, p.radius)
                for wx, wc, wr in dyn_parts:
                    _write_batch(fh, wx, wc, wr)
                fh.flush()
            os.replace(tmp_path, out_path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return {
            "ply_path": str(out_path),
            "mode": mode,
            "reconstruction_mode": resolved_rec_mode,
            "points": int(total_pts),
            "bytes": int(out_path.stat().st_size),
        }

    def export_trajectories_json(self, out_path: str | Path) -> Path:
        p = Path(out_path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        out: dict[str, Any] = {"dynamic_format_version": DYNAMIC_FORMAT_VERSION, "objects": {}}
        if self.has_dynamic and self._traj is not None:
            tr = self._traj
            for oid in sorted(self.index_body.get("objects", {}).keys(), key=lambda s: int(s)):
                oi = int(oid)
                m = tr["obj_id"] == oi
                idx = np.nonzero(m)[0]
                out["objects"][oid] = {
                    "meta": self.index_body["objects"][oid],
                    "samples": [
                        {
                            "ref_ts_ns": int(tr["ref_ts_ns"][k]),
                            "obs_ts_ns": int(tr["obs_ts_ns"][k]),
                            "pos": [float(x) for x in tr["pos"][k]],
                            "yaw_rad": float(tr["yaw_rad"][k]),
                            "vel": [float(x) for x in tr["vel"][k]],
                            "yaw_rate": float(tr["yaw_rate"][k]),
                            "state_kind": str(tr["state_kind"][k]),
                            "lifecycle": str(tr["lifecycle"][k]),
                            "visibility": str(tr["visibility"][k]),
                        }
                        for k in idx.tolist()
                    ],
                }
        _atomic_write_bytes(p, json.dumps(out, indent=2).encode("utf-8"))
        return p
