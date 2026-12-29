"""spatial mapping-04: Byte-budgeted GPU (L1) / CPU (L2) / SSD (L3) hierarchical chunk residency manager."""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Iterable

import numpy as np
import torch

from kineticworld.mapping.spatial.chunk import ChunkPayload, SpatialChunk, SpatialChunkMap
from kineticworld.mapping.spatial.coords import ChunkKey, local_to_world_np, local_to_world_torch
from kineticworld.mapping.spatial.lod import LOD_HIGH
from kineticworld.mapping.spatial.persistence import PersistentWorldStore


@dataclass
class _GPUResidentEntry:
    key: ChunkKey
    lod_level: int
    version: int
    xyz: torch.Tensor
    rgb: torch.Tensor
    radius: torch.Tensor
    q: torch.Tensor | None
    n_bytes: int
    pin_count: int = 0
    ready_event: Any = None
    last_use_events: list[Any] | None = None


@dataclass
class _RetiredGPUEntry:
    entry: _GPUResidentEntry
    events: list[Any]


class HierarchicalResidencyManager:
    """Manages L1 (GPU Active), L2 (CPU Cache), and L3 (SSD Persistent) chunks under strict byte budgets."""

    def __init__(
        self,
        chunk_map: SpatialChunkMap,
        store: PersistentWorldStore | None = None,
        dev: torch.device | None = None,
        max_gpu_bytes: int = 768 * 1024 * 1024,
        max_cpu_bytes: int = 1024 * 1024 * 1024,
        max_prefetch_queue: int = 32,
        max_prefetch_workers: int = 2,
    ) -> None:
        self.chunk_map = chunk_map
        self.store = store
        self.dev = (
            dev if dev is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.max_gpu_bytes = max(16 * 1024 * 1024, int(max_gpu_bytes))
        self.max_cpu_bytes = max(16 * 1024 * 1024, int(max_cpu_bytes))
        self.max_prefetch_queue = max(1, int(max_prefetch_queue))

        self._lock = threading.RLock()
        # L1: (ChunkKey, lod_level, chunk_version) -> _GPUResidentEntry
        self._l1: OrderedDict[tuple[ChunkKey, int, int], _GPUResidentEntry] = OrderedDict()
        self._l1_bytes: int = 0
        self._l1_retired: list[_RetiredGPUEntry] = []

        # L2: ChunkKey -> (ChunkPayload, version)
        self._l2: OrderedDict[ChunkKey, ChunkPayload] = OrderedDict()
        self._l2_versions: dict[ChunkKey, int] = {}
        self._l2_bytes: int = 0
        self._cpu_pins: dict[ChunkKey, int] = {}

        # Versioned snapshot payload retention for active SceneSnapshots (zero payload array copy)
        self._snapshot_retained: dict[tuple[ChunkKey, int], ChunkPayload] = {}
        self._snapshot_retained_gpu: dict[tuple[ChunkKey, int], Any] = {}
        self._snapshot_refcounts: dict[tuple[ChunkKey, int], int] = {}

        # Bounded async prefetch pool (L3 SSD -> L2 CPU)
        self._prefetch_pool = ThreadPoolExecutor(
            max_workers=max(1, int(max_prefetch_workers)),
            thread_name_prefix="kineticworld-chunk-pf",
        )
        self._prefetch_futs: dict[ChunkKey, Future] = {}
        self._prefetch_errors: deque[str] = deque(maxlen=128)
        self._closed: bool = False

        # Telemetry counters
        self.l1_hits: int = 0
        self.l1_misses: int = 0
        self.l2_hits: int = 0
        self.l2_misses: int = 0
        self.l3_reads: int = 0
        self.l3_writes: int = 0
        self.dirty_writebacks: int = 0
        self.gpu_evictions: int = 0
        self.cpu_evictions: int = 0
        self.prefetch_submitted: int = 0
        self.prefetch_dropped: int = 0
        self.errors: list[str] = []

        self.chunk_map.residency_mgr = self

    def seed_from_map(self, persist_if_over_cpu_budget: bool = True) -> None:
        """Register all currently loaded chunks inside L2 CPU cache and flush excess to L3 if needed."""
        with self._lock:
            for key, ch in self.chunk_map.chunks.items():
                if ch.payload is not None:
                    self._put_l2_locked(
                        key,
                        ch.payload,
                        version=ch.meta.version,
                        persist_on_evict=persist_if_over_cpu_budget,
                    )

    def is_version_retained(self, key: ChunkKey, version: int) -> bool:
        with self._lock:
            return self._snapshot_refcounts.get((key, int(version)), 0) > 0

    def get_l1_gpu_tuple(
        self, key: ChunkKey, version: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        with self._lock:
            ent = self._l1.get((key, LOD_HIGH, int(version)))
            if ent is None:
                return None
            return (ent.xyz, ent.rgb, ent.radius)

    def retain_gpu_if_missing(self, key: ChunkKey, version: int, gpu_staged: Any) -> None:
        if gpu_staged is None:
            return
        vk = (key, int(version))
        with self._lock:
            if (
                self._snapshot_refcounts.get(vk, 0) > 0
                and vk not in self._snapshot_retained
                and vk not in self._snapshot_retained_gpu
            ):
                self._snapshot_retained_gpu[vk] = gpu_staged

    def pin_snapshot(self, spatial_scene: Any) -> None:
        """Retain immutable payload references for every chunk version in an active SpatialSceneSnapshot."""
        if spatial_scene is None:
            return
        with self._lock:
            for key, meta in spatial_scene.chunks.items():
                vk = (key, int(meta.version))
                cnt = self._snapshot_refcounts.get(vk, 0) + 1
                self._snapshot_refcounts[vk] = cnt
                if vk not in self._snapshot_retained and vk not in self._snapshot_retained_gpu:
                    p = None
                    if key in self._l2 and self._l2_versions.get(key) == int(meta.version):
                        p = self._l2[key]
                    if p is None:
                        ch = self.chunk_map.chunks.get(key)
                        if ch is not None and ch.meta.version == int(meta.version):
                            if ch.payload is not None:
                                p = ch.payload
                            elif (
                                key,
                                LOD_HIGH,
                                int(meta.version),
                            ) not in self._l1 and ch._gpu_staged is not None:
                                self._snapshot_retained_gpu[vk] = ch._gpu_staged
                    if p is not None:
                        self._snapshot_retained[vk] = p

    def unpin_snapshot(self, spatial_scene: Any) -> None:
        """Release snapshot-version payload retentions once all snapshot leases & CUDA events retire."""
        if spatial_scene is None:
            return
        with self._lock:
            self._gc_l1_retired_locked()
            for key, meta in spatial_scene.chunks.items():
                vk = (key, int(meta.version))
                cur = self._snapshot_refcounts.get(vk, 0)
                if cur <= 1:
                    self._snapshot_refcounts.pop(vk, None)
                    self._snapshot_retained.pop(vk, None)
                    self._snapshot_retained_gpu.pop(vk, None)
                    # Retire superseded unpinned L1 entries for this version cleanly
                    cur_ch = self.chunk_map.chunks.get(key)
                    cur_ver = cur_ch.meta.version if cur_ch is not None else -1
                    if int(meta.version) != cur_ver:
                        for lk in list(self._l1.keys()):
                            if (
                                lk[0] == key
                                and lk[2] == int(meta.version)
                                and self._l1[lk].pin_count == 0
                            ):
                                self._retire_l1_key_locked(lk)
                else:
                    self._snapshot_refcounts[vk] = cur - 1

    def _retire_l1_key_locked(self, lk: tuple[ChunkKey, int, int]) -> None:
        ent = self._l1.pop(lk, None)
        if ent is None:
            return
        evs = list(ent.last_use_events or [])
        if ent.ready_event is not None:
            evs.append(ent.ready_event)
        live_evs = []
        for ev in evs:
            try:
                if not ev.query():
                    live_evs.append(ev)
            except Exception as exc:
                self.errors.append(f"retired gpu event error: {exc}")
                live_evs.append(ev)
        if live_evs:
            self._l1_retired.append(_RetiredGPUEntry(ent, live_evs))
        else:
            self._l1_bytes = max(0, self._l1_bytes - ent.n_bytes)

    def _entry_gpu_events_done(self, entry: _GPUResidentEntry) -> bool:
        if entry.ready_event is not None:
            try:
                if not entry.ready_event.query():
                    return False
            except Exception as exc:
                self.errors.append(f"gpu ready_event error: {exc}")
                return False
        if entry.last_use_events:
            still = []
            for ev in entry.last_use_events:
                try:
                    if not ev.query():
                        still.append(ev)
                except Exception as exc:
                    self.errors.append(f"gpu use_event error: {exc}")
                    still.append(ev)
            entry.last_use_events = still
            return len(still) == 0
        return True

    def _gc_l1_retired_locked(self) -> None:
        if not self._l1_retired:
            return
        kept: list[_RetiredGPUEntry] = []
        for ret in self._l1_retired:
            still = []
            for ev in ret.events:
                try:
                    if not ev.query():
                        still.append(ev)
                except Exception as exc:
                    self.errors.append(f"retired gpu event error: {exc}")
                    still.append(ev)
            if not still:
                self._l1_bytes = max(0, self._l1_bytes - ret.entry.n_bytes)
            else:
                ret.events = still
                kept.append(ret)
        self._l1_retired = kept

    def _evict_l1_to_budget_locked(
        self, needed_bytes: int, exclude_keys: set[tuple[ChunkKey, int, int]]
    ) -> None:
        self._gc_l1_retired_locked()
        while self._l1 and (self._l1_bytes + needed_bytes > self.max_gpu_bytes):
            victim_k: tuple[ChunkKey, int, int] | None = None
            for k, entry in self._l1.items():
                if k in exclude_keys or entry.pin_count > 0:
                    continue
                victim_k = k
                break
            if victim_k is None:
                # All cached GPU entries are pinned for active frame
                break
            ent_v = self._l1.get(victim_k)
            ck = victim_k[0]
            ch = self.chunk_map.chunks.get(ck)
            if (
                ent_v is not None
                and victim_k[1] == LOD_HIGH
                and ch is not None
                and ch.meta.version == victim_k[2]
                and ch.payload is None
                and ch._gpu_staged is None
            ):
                mat_p = ch.materialize_payload(
                    self.chunk_map.chunk_size_m, fallback_gpu=(ent_v.xyz, ent_v.rgb, ent_v.radius)
                )
                if mat_p is not None:
                    self._put_l2_locked(ck, mat_p, version=ch.meta.version, persist_on_evict=True)
            elif (
                ent_v is not None
                and victim_k[1] == LOD_HIGH
                and self._snapshot_refcounts.get((ck, victim_k[2]), 0) > 0
                and (ck, victim_k[2]) not in self._snapshot_retained
                and (ck, victim_k[2]) not in self._snapshot_retained_gpu
            ):
                u8_t = torch.clamp(torch.round(ent_v.rgb * 255.0), 0, 255).to(torch.uint8)
                self._snapshot_retained_gpu[(ck, victim_k[2])] = (
                    ent_v.xyz,
                    u8_t,
                    ent_v.radius.half(),
                )
            self.gpu_evictions += 1
            self._retire_l1_key_locked(victim_k)

            # Update metadata residency back to L2 or L3 if no other LOD remains on GPU
            if ch is not None and not any(lk[0] == ck for lk in self._l1):
                res = "CPU_CACHE" if ck in self._l2 else "SSD_PERSISTED"
                ch.meta = replace(ch.meta, residency=res)

    def _evict_l2_to_budget_locked(self, needed_bytes: int, persist_on_evict: bool = True) -> None:
        while self._l2 and (self._l2_bytes + needed_bytes > self.max_cpu_bytes):
            victim_k: ChunkKey | None = None
            for k in self._l2.keys():
                if self._cpu_pins.get(k, 0) > 0:
                    continue
                victim_k = k
                break
            if victim_k is None:
                break
            ch = self.chunk_map.chunks.get(victim_k)
            payload = self._l2[victim_k]
            # Never silently discard an unpersisted dirty chunk!
            if ch is not None and ch.meta.dirty:
                if self.store is None or not persist_on_evict:
                    # Cannot drop dirty chunk without persistence store: try another clean victim or keep
                    clean_alt = next(
                        (
                            ak
                            for ak in self._l2.keys()
                            if self._cpu_pins.get(ak, 0) == 0
                            and (
                                self.chunk_map.chunks.get(ak) is None
                                or not self.chunk_map.chunks[ak].meta.dirty
                            )
                        ),
                        None,
                    )
                    if clean_alt is None:
                        raise MemoryError(
                            f"L2 CPU budget exceeded ({self._l2_bytes}/{self.max_cpu_bytes} B) and dirty chunk "
                            f"{victim_k.id_str} has no L3 store for writeback"
                        )
                    victim_k = clean_alt
                    ch = self.chunk_map.chunks.get(victim_k)
                    payload = self._l2[victim_k]
                else:
                    ch_to_save = SpatialChunk(meta=ch.meta, payload=payload)
                    self.store.save_world(self.chunk_map, keys=[victim_k], build_lods=True)
                    self.l3_writes += 1
                    self.dirty_writebacks += 1
                    ch.meta = replace(ch.meta, persisted=True, dirty=False)
            popped = self._l2.pop(victim_k)
            self._l2_bytes = max(0, self._l2_bytes - popped.memory_bytes())
            self.cpu_evictions += 1
            if ch is not None:
                ch.payload = None
                if not any(lk[0] == victim_k for lk in self._l1):
                    ch.meta = replace(ch.meta, residency="SSD_PERSISTED")

    def _put_l2_locked(
        self, key: ChunkKey, payload: ChunkPayload, version: int = 1, persist_on_evict: bool = True
    ) -> None:
        nb = payload.memory_bytes()
        if key in self._l2:
            old = self._l2.pop(key)
            self._l2_bytes = max(0, self._l2_bytes - old.memory_bytes())
        self._evict_l2_to_budget_locked(nb, persist_on_evict=persist_on_evict)
        self._l2[key] = payload
        self._l2_versions[key] = int(version)
        self._l2_bytes += nb
        ch = self.chunk_map.chunks.get(key)
        if ch is not None:
            ch.payload = payload
            if not any(lk[0] == key for lk in self._l1):
                ch.meta = replace(ch.meta, residency="CPU_CACHE")

    def get_cached_cpu(self, key: ChunkKey, version: int | None = None) -> ChunkPayload | None:
        with self._lock:
            if version is not None:
                ret = self._snapshot_retained.get((key, int(version)))
                if ret is not None:
                    return ret
                if key in self._l2 and self._l2_versions.get(key) == int(version):
                    self._l2.move_to_end(key)
                    return self._l2[key]
                return None
            if key in self._l2:
                self._l2.move_to_end(key)
                return self._l2[key]
            return None

    def _invalidate_stale_l1_locked(self, key: ChunkKey, keep_version: int | None) -> None:
        for lk in list(self._l1.keys()):
            if lk[0] != key:
                continue
            if keep_version is not None and lk[2] == keep_version:
                continue
            # Preserve entries pinned by an active frame OR retained by an active SceneSnapshot
            if self._l1[lk].pin_count > 0 or self._snapshot_refcounts.get((key, lk[2]), 0) > 0:
                continue
            self._retire_l1_key_locked(lk)

    def remove_chunk(self, key: ChunkKey) -> None:
        with self._lock:
            self._invalidate_stale_l1_locked(key, keep_version=None)
            old = self._l2.pop(key, None)
            self._l2_versions.pop(key, None)
            if old is not None:
                self._l2_bytes = max(0, self._l2_bytes - old.memory_bytes())

    def apply_committed_changes(
        self, touched: dict[ChunkKey, SpatialChunk], removed: set[ChunkKey]
    ) -> None:
        """Atomically publish committed transaction chunk updates/removals into L1/L2 residency."""
        with self._lock:
            for key in removed:
                self._invalidate_stale_l1_locked(key, keep_version=None)
                old = self._l2.pop(key, None)
                self._l2_versions.pop(key, None)
                if old is not None:
                    self._l2_bytes = max(0, self._l2_bytes - old.memory_bytes())
            for key, ch in touched.items():
                self._invalidate_stale_l1_locked(key, keep_version=ch.meta.version)
                if ch.payload is not None:
                    self._put_l2_locked(
                        key, ch.payload, version=ch.meta.version, persist_on_evict=True
                    )

    def put_chunk_cpu(self, ch: SpatialChunk) -> None:
        if ch.payload is None:
            return
        with self._lock:
            self._invalidate_stale_l1_locked(ch.key, keep_version=ch.meta.version)
            self._put_l2_locked(ch.key, ch.payload, version=ch.meta.version, persist_on_evict=True)

    def acquire_chunk_cpu(
        self,
        key: ChunkKey,
        expected_sha256: str | None = None,
        expected_version: int | None = None,
    ) -> ChunkPayload | None:
        """Fetch ChunkPayload from L2 CPU cache or load transparently from L3 SSD store."""
        with self._lock:
            if expected_version is not None:
                vk_req = (key, int(expected_version))
                ret = self._snapshot_retained.get(vk_req)
                if ret is not None:
                    self.l2_hits += 1
                    return ret
                ret_gpu = self._snapshot_retained_gpu.get(vk_req)
                if ret_gpu is not None:
                    from kineticworld.mapping.spatial.coords import chunk_origin_np

                    tmp_ch = self.chunk_map.chunks.get(key)
                    if tmp_ch is None or tmp_ch.meta.version != int(expected_version):
                        orig = chunk_origin_np(key, self.chunk_map.chunk_size_m)
                        from kineticworld.mapping.spatial.chunk import (
                            SpatialChunk,
                            ChunkMetadata,
                            ChunkLODMetadata,
                        )
                        from kineticworld.mapping.spatial.confidence import ChunkQualityStats

                        w_t, rgb_u8_t, rad_f16_t = ret_gpu
                        loc_t = w_t.to(torch.float32) - torch.tensor(
                            orig, dtype=torch.float32, device=w_t.device
                        )
                        n_k = int(w_t.shape[0])
                        t_sc = np.array([0.0], dtype=np.float64)
                        t_sc.setflags(write=False)
                        from kineticworld.mapping.spatial.chunk import (
                            _const_view,
                            _C_NOBS_2,
                            _C_FAR_F,
                            _C_QK_CONF,
                            _C_CONF_85,
                        )

                        ret_p = ChunkPayload(
                            local_xyz=np.ascontiguousarray(loc_t.cpu().numpy()),
                            rgb=np.ascontiguousarray(rgb_u8_t.cpu().numpy()),
                            radius=np.ascontiguousarray(rad_f16_t.cpu().numpy()),
                            q=np.ascontiguousarray(rad_f16_t.cpu().numpy()),
                            n_obs=_const_view(_C_NOBS_2, n_k),
                            t_seen=_const_view(t_sc, n_k),
                            farflag=_const_view(_C_FAR_F, n_k),
                            quality_kind=_const_view(_C_QK_CONF, n_k),
                            confidence=_const_view(_C_CONF_85, n_k),
                        )
                    else:
                        ret_p = tmp_ch.materialize_payload(
                            self.chunk_map.chunk_size_m, fallback_gpu=ret_gpu
                        )
                    if ret_p is not None:
                        self._snapshot_retained[vk_req] = ret_p
                        self.l2_hits += 1
                        return ret_p
            if key in self._l2 and (
                expected_version is None or self._l2_versions.get(key) == int(expected_version)
            ):
                self.l2_hits += 1
                self._l2.move_to_end(key)
                return self._l2[key]
            ch = self.chunk_map.chunks.get(key)
            if ch is None:
                return None
            if expected_version is None or ch.meta.version == int(expected_version):
                if ch.payload is not None:
                    self.l2_hits += 1
                    self._put_l2_locked(
                        key, ch.payload, version=ch.meta.version, persist_on_evict=True
                    )
                    return ch.payload
                ent_l1 = self._l1.get((key, LOD_HIGH, ch.meta.version))
                fb_gpu = (ent_l1.xyz, ent_l1.rgb, ent_l1.radius) if ent_l1 is not None else None
                mat_p = ch.materialize_payload(self.chunk_map.chunk_size_m, fallback_gpu=fb_gpu)
                if mat_p is not None:
                    self.l2_hits += 1
                    self._put_l2_locked(key, mat_p, version=ch.meta.version, persist_on_evict=True)
                    return mat_p
            self.l2_misses += 1
            if self.store is None:
                return None
            sha_want = expected_sha256 if expected_sha256 is not None else (ch.meta.sha256 or None)
            ver_put = ch.meta.version
        # Perform SSD read outside residency lock
        try:
            payload = self.store.read_chunk(key, expected_sha256=sha_want)
        except Exception as exc:
            msg = f"L3 read failed {key.id_str}: {exc}"
            with self._lock:
                self.errors.append(msg)
                self._prefetch_errors.append(msg)
            raise
        with self._lock:
            self.l3_reads += 1
            self._put_l2_locked(key, payload, version=ver_put, persist_on_evict=True)
            return payload

    def request_prefetch(self, keys: Iterable[ChunkKey]) -> int:
        """Asynchronously warm missing L3 chunks into L2 CPU cache up to bounded queue depth."""
        if self._closed or self.store is None:
            return 0
        queued = 0
        with self._lock:
            done_k = [k for k, fut in self._prefetch_futs.items() if fut.done()]
            for k in done_k:
                fut = self._prefetch_futs.pop(k, None)
                if fut is not None and not fut.cancelled():
                    exc = fut.exception()
                    if exc is not None:
                        msg = f"prefetch error {k.id_str}: {exc}"
                        if msg not in self.errors[-4:]:
                            self.errors.append(msg)
                        self._prefetch_errors.append(msg)
            for k in keys:
                if k in self._l2 or k in self._prefetch_futs:
                    continue
                ch = self.chunk_map.chunks.get(k)
                if ch is None:
                    continue
                if len(self._prefetch_futs) >= self.max_prefetch_queue:
                    self.prefetch_dropped += 1
                    continue
                exp_sha = ch.meta.sha256 or None
                exp_ver = ch.meta.version
                self._prefetch_futs[k] = self._prefetch_pool.submit(
                    self.acquire_chunk_cpu, k, expected_sha256=exp_sha, expected_version=exp_ver
                )
                self.prefetch_submitted += 1
                queued += 1
        return queued

    def raise_if_errors(self) -> None:
        with self._lock:
            done_k = [k for k, fut in self._prefetch_futs.items() if fut.done()]
            for k in done_k:
                fut = self._prefetch_futs.pop(k, None)
                if fut is not None and not fut.cancelled():
                    exc = fut.exception()
                    if exc is not None:
                        msg = f"prefetch error {k.id_str}: {exc}"
                        self.errors.append(msg)
                        self._prefetch_errors.append(msg)
            if self.errors:
                raise RuntimeError("; ".join(self.errors[-3:]))

    def try_get_chunk_gpu(
        self,
        key: ChunkKey,
        lod_level: int = LOD_HIGH,
        allow_load_cpu: bool = True,
        expected_version: int | None = None,
        expected_sha256: str | None = None,
        chunk_origin: tuple[float, float, float] | None = None,
    ) -> _GPUResidentEntry | None:
        """Acquire GPU-resident tensors for exact `(key, lod_level, version)`, promoting L2/L3 only if permitted."""
        lod_i = int(lod_level)
        with self._lock:
            self._gc_l1_retired_locked()
            ch = self.chunk_map.chunks.get(key)
            if expected_version is not None:
                target_ver = int(expected_version)
            elif ch is not None:
                target_ver = int(ch.meta.version)
            else:
                return None

            ck_lod_ver = (key, lod_i, target_ver)
            if ck_lod_ver in self._l1:
                ent = self._l1[ck_lod_ver]
                self.l1_hits += 1
                self._l1.move_to_end(ck_lod_ver)
                return ent
            self.l1_misses += 1

            origin_val = chunk_origin
            if origin_val is None and ch is not None:
                origin_val = ch.meta.origin

            payload = self._snapshot_retained.get((key, target_ver))
            staged_gpu = (
                self._snapshot_retained_gpu.get((key, target_ver)) if lod_i == LOD_HIGH else None
            )
            if staged_gpu is None:
                staged_gpu = (
                    getattr(ch, "_gpu_staged", None)
                    if (
                        lod_i == LOD_HIGH
                        and ch is not None
                        and ch.meta.version == target_ver
                        and not self.chunk_map._in_txn
                    )
                    else None
                )
            if payload is None and key in self._l2 and self._l2_versions.get(key) == target_ver:
                self.l2_hits += 1
                self._l2.move_to_end(key)
                payload = self._l2[key]
            elif (
                payload is None
                and ch is not None
                and ch.meta.version == target_ver
                and ch.payload is not None
            ):
                self.l2_hits += 1
                payload = ch.payload
                self._put_l2_locked(key, payload, version=target_ver, persist_on_evict=True)

        if payload is None and staged_gpu is None:
            if not allow_load_cpu:
                return None
            payload = self.acquire_chunk_cpu(
                key, expected_sha256=expected_sha256, expected_version=target_ver
            )
            if payload is None:
                return None

        if staged_gpu is not None and self.dev.type == "cuda":
            w_t, rgb_u8_t, rad_f16_t = staged_gpu
            try:
                xyz_t = w_t if w_t.is_contiguous() else w_t.contiguous()
                rgb_t = rgb_u8_t.to(torch.float32) * (1.0 / 255.0)
                rad_t = rad_f16_t.to(torch.float32)
                q_t = None
                ready_ev = None
                if ch is not None and ch.meta.version == target_ver:
                    ch._gpu_staged = None
                actual_bytes = (
                    xyz_t.numel() * xyz_t.element_size()
                    + rgb_t.numel() * rgb_t.element_size()
                    + rad_t.numel() * rad_t.element_size()
                )
                ent = _GPUResidentEntry(
                    key=key,
                    lod_level=lod_i,
                    version=target_ver,
                    xyz=xyz_t,
                    rgb=rgb_t,
                    radius=rad_t,
                    q=q_t,
                    n_bytes=int(actual_bytes),
                    pin_count=0,
                    ready_event=ready_ev,
                    last_use_events=[],
                )
                with self._lock:
                    if ck_lod_ver in self._l1:
                        old = self._l1.pop(ck_lod_ver)
                        self._l1_bytes = max(0, self._l1_bytes - old.n_bytes)
                    self._evict_l1_to_budget_locked(ent.n_bytes, exclude_keys={ck_lod_ver})
                    self._l1[ck_lod_ver] = ent
                    self._l1_bytes += ent.n_bytes
                    ch_cur = self.chunk_map.chunks.get(key)
                    if (
                        ch_cur is not None
                        and ch_cur.meta.version == target_ver
                        and not self.chunk_map._in_txn
                    ):
                        ch_cur.meta = replace(ch_cur.meta, residency="GPU_ACTIVE")
                return ent
            except Exception:
                pass

        if lod_i == LOD_HIGH:
            loc_np = payload.local_xyz
            rgb_np = payload.rgb
            rad_np = payload.radius
            q_np = payload.q
        else:
            if payload.lods is None:
                from kineticworld.mapping.spatial.lod import build_chunk_lods

                lods_built = build_chunk_lods(
                    payload.local_xyz,
                    payload.rgb,
                    payload.radius,
                    payload.confidence,
                    voxel_m=self.chunk_map.voxel_m,
                )
                payload = replace(payload, lods=lods_built)
                with self._lock:
                    if (key, target_ver) in self._snapshot_retained:
                        self._snapshot_retained[(key, target_ver)] = payload
                    if key in self._l2 and self._l2_versions.get(key) == target_ver:
                        self._l2[key] = payload
            tier = payload.lods.get(lod_i) if payload and payload.lods else None
            if tier is None:
                loc_np, rgb_np, rad_np, q_np = (
                    payload.local_xyz,
                    payload.rgb,
                    payload.radius,
                    payload.q,
                )
            else:
                loc_np, rgb_np, rad_np, q_np = tier.local_xyz, tier.rgb, tier.radius, None

        if origin_val is None:
            from kineticworld.mapping.spatial.coords import chunk_origin_np

            origin_arr = chunk_origin_np(key, self.chunk_map.chunk_size_m)
        else:
            origin_arr = np.asarray(origin_val, dtype=np.float64)

        n = int(len(loc_np))
        gpu_bytes = n * (12 + 12 + 4)

        with self._lock:
            self._evict_l1_to_budget_locked(gpu_bytes, exclude_keys={ck_lod_ver})

        try:
            if self.dev.type == "cuda":
                loc_t = torch.from_numpy(np.ascontiguousarray(loc_np, dtype=np.float32)).to(
                    self.dev, non_blocking=False
                )
                xyz_t = local_to_world_torch(loc_t, origin_arr)
                rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_np, dtype=np.uint8)).to(
                    self.dev
                ).to(torch.float32) * (1.0 / 255.0)
                rad_t = (
                    torch.from_numpy(np.ascontiguousarray(rad_np, dtype=np.float16))
                    .to(self.dev)
                    .to(torch.float32)
                )
                q_t = None
            else:
                w_np = local_to_world_np(loc_np, origin_arr, out_dtype=np.float32)
                xyz_t = torch.from_numpy(w_np).to(self.dev, non_blocking=False)
                rgb_t = torch.from_numpy(rgb_np).to(self.dev, dtype=torch.float32) / 255.0
                rad_t = torch.from_numpy(rad_np.astype(np.float32)).to(self.dev)
                q_t = None
            ready_ev = None
            if self.dev.type == "cuda" and torch.cuda.is_available():
                ready_ev = torch.cuda.Event()
                ready_ev.record(torch.cuda.current_stream(self.dev))
        except Exception as exc:
            with self._lock:
                self.errors.append(f"L1 GPU upload failed {key.id_str}: {exc}")
            raise

        actual_bytes = (
            xyz_t.numel() * xyz_t.element_size()
            + rgb_t.numel() * rgb_t.element_size()
            + rad_t.numel() * rad_t.element_size()
            + (q_t.numel() * q_t.element_size() if q_t is not None else 0)
        )
        ent = _GPUResidentEntry(
            key=key,
            lod_level=lod_i,
            version=target_ver,
            xyz=xyz_t,
            rgb=rgb_t,
            radius=rad_t,
            q=q_t,
            n_bytes=int(actual_bytes),
            pin_count=0,
            ready_event=ready_ev,
            last_use_events=[],
        )
        with self._lock:
            if ck_lod_ver in self._l1:
                old = self._l1.pop(ck_lod_ver)
                self._l1_bytes = max(0, self._l1_bytes - old.n_bytes)
            self._evict_l1_to_budget_locked(ent.n_bytes, exclude_keys={ck_lod_ver})
            self._l1[ck_lod_ver] = ent
            self._l1_bytes += ent.n_bytes
            ch_cur = self.chunk_map.chunks.get(key)
            if (
                ch_cur is not None
                and ch_cur.meta.version == target_ver
                and not self.chunk_map._in_txn
            ):
                ch_cur.meta = replace(ch_cur.meta, residency="GPU_ACTIVE")
        return ent

    def _resolve_l1_key_locked(self, k: tuple) -> tuple[ChunkKey, int, int] | None:
        if len(k) == 3:
            return (k[0], int(k[1]), int(k[2]))
        key, lod = k[0], int(k[1])
        ch = self.chunk_map.chunks.get(key)
        if ch is not None and (key, lod, ch.meta.version) in self._l1:
            return (key, lod, ch.meta.version)
        for cand in reversed(self._l1.keys()):
            if cand[0] == key and cand[1] == lod:
                return cand
        return None

    def pin_l1(self, keys: Iterable[tuple]) -> None:
        with self._lock:
            for k in keys:
                rk = self._resolve_l1_key_locked(k)
                ent = self._l1.get(rk) if rk is not None else None
                if ent is not None and rk is not None:
                    ent.pin_count += 1
                    self._l1.move_to_end(rk)

    def unpin_l1(self, keys: Iterable[tuple], render_done_event: Any = None) -> None:
        with self._lock:
            for k in keys:
                rk = self._resolve_l1_key_locked(k)
                ent = self._l1.get(rk) if rk is not None else None
                if ent is not None:
                    ent.pin_count = max(0, ent.pin_count - 1)
                    if render_done_event is not None:
                        if ent.last_use_events is None:
                            ent.last_use_events = []
                        ent.last_use_events.append(render_done_event)
                        if len(ent.last_use_events) > 8:
                            kept_evs = []
                            for e in ent.last_use_events:
                                try:
                                    if not e.query():
                                        kept_evs.append(e)
                                except Exception as exc:
                                    self.errors.append(f"unpin event query error: {exc}")
                                    kept_evs.append(e)
                            ent.last_use_events = kept_evs[-8:]

    def pin_cpu(self, keys: Iterable[ChunkKey]) -> None:
        with self._lock:
            for k in keys:
                self._cpu_pins[k] = self._cpu_pins.get(k, 0) + 1
                if k in self._l2:
                    self._l2.move_to_end(k)

    def unpin_cpu(self, keys: Iterable[ChunkKey]) -> None:
        with self._lock:
            for k in keys:
                cur = self._cpu_pins.get(k, 0)
                if cur <= 1:
                    self._cpu_pins.pop(k, None)
                else:
                    self._cpu_pins[k] = cur - 1

    def flush_dirty_to_l3(self, build_lods: bool = True) -> int:
        """Persist all dirty chunks cleanly to L3 SSD store."""
        if self.store is None:
            return 0
        if hasattr(self.chunk_map, "materialize_all_pending") and not getattr(
            self.chunk_map, "_in_txn", False
        ):
            self.chunk_map.materialize_all_pending()
        if hasattr(self.chunk_map, "flush_archived_tails") and not getattr(
            self.chunk_map, "_in_txn", False
        ):
            self.chunk_map.flush_archived_tails(build_lods=build_lods, compute_sha=False)
        with self._lock:
            dirty_keys = [k for k, ch in self.chunk_map.chunks.items() if ch.meta.dirty]
        if not dirty_keys:
            return 0
        res = self.store.save_world(self.chunk_map, keys=dirty_keys, build_lods=build_lods)
        with self._lock:
            self.l3_writes += int(res.get("written_chunks", 0))
        return int(res.get("written_chunks", 0))

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._gc_l1_retired_locked()
            done_k = [k for k, fut in self._prefetch_futs.items() if fut.done()]
            for k in done_k:
                fut = self._prefetch_futs.pop(k, None)
                if fut is not None and not fut.cancelled():
                    exc = fut.exception()
                    if exc is not None:
                        msg = f"prefetch error {k.id_str}: {exc}"
                        if msg not in self.errors[-4:]:
                            self.errors.append(msg)
                        self._prefetch_errors.append(msg)
            ssd_b = self.store.ssd_bytes() if self.store is not None else 0
            return {
                "total_chunks": len(self.chunk_map.chunks),
                "total_points": int(self.chunk_map.total_points()),
                "l1_gpu_chunks": len(self._l1),
                "l1_gpu_bytes": int(self._l1_bytes),
                "l1_gpu_budget_bytes": int(self.max_gpu_bytes),
                "l1_retired_pending": len(self._l1_retired),
                "l2_cpu_chunks": len(self._l2),
                "l2_cpu_bytes": int(self._l2_bytes),
                "l2_cpu_budget_bytes": int(self.max_cpu_bytes),
                "l3_ssd_bytes": int(ssd_b),
                "snapshot_retained_versions": len(self._snapshot_retained),
                "l1_hits": int(self.l1_hits),
                "l1_misses": int(self.l1_misses),
                "l2_hits": int(self.l2_hits),
                "l2_misses": int(self.l2_misses),
                "l3_reads": int(self.l3_reads),
                "l3_writes": int(self.l3_writes),
                "dirty_writebacks": int(self.dirty_writebacks),
                "gpu_evictions": int(self.gpu_evictions),
                "cpu_evictions": int(self.cpu_evictions),
                "prefetch_submitted": int(self.prefetch_submitted),
                "prefetch_dropped": int(self.prefetch_dropped),
                "prefetch_errors": len(self._prefetch_errors),
                "errors": list(self.errors),
            }

    def close(self, timeout_s: float = 5.0) -> None:
        self._closed = True
        with self._lock:
            futs = list(self._prefetch_futs.values())
            for f in futs:
                f.cancel()
        for f in futs:
            if not f.cancelled():
                try:
                    f.result(timeout=min(1.0, float(timeout_s)))
                except Exception as exc:
                    with self._lock:
                        self.errors.append(f"close prefetch error: {exc}")
        self._prefetch_pool.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            self._prefetch_futs.clear()
            self._snapshot_retained.clear()
            self._snapshot_refcounts.clear()
            self._l1.clear()
            self._l1_retired.clear()
            self._l2.clear()
            self._l2_versions.clear()
            self._l1_bytes = 0
            self._l2_bytes = 0
