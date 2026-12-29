"""dynamic reconstruction-01: Bounded object identity registry with slot generations, lifecycle states, and CoW rollback."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any


class ObjectLifecycleState(str, Enum):
    TENTATIVE = "TENTATIVE"
    ACTIVE = "ACTIVE"
    OCCLUDED = "OCCLUDED"
    DORMANT = "DORMANT"
    RETIRED = "RETIRED"


class IdentityConflictError(RuntimeError):
    """Raised when conflicting observations claim the same source identity within one update."""


class IdentityCapacityError(RuntimeError):
    """Raised when active pinned tracks exceed configured capacity and none can be evicted safely."""


@dataclass(frozen=True)
class ObjectIdentityRecord:
    """Immutable record describing one tracked object's persistent identity, slot, and lifecycle."""

    obj_id: int
    session_id: str
    source_uid: str
    category: str
    deformable: bool
    slot_idx: int
    slot_gen: int
    lifecycle: ObjectLifecycleState
    created_ts_ns: int
    last_seen_ts_ns: int
    obs_count: int = 1
    missed_updates: int = 0
    retired_ts_ns: int | None = None
    source_mode: str = "oracle_assisted"


class DynamicIdentityRegistry:
    """Stable uint64 object IDs decoupled from bounded storage slots `(slot_idx, slot_gen)`."""

    def __init__(
        self,
        max_slots: int = 4096,
        session_id: str = "default",
        start_obj_id: int = 1,
        min_active_obs: int = 2,
        dormant_after_s: float = 0.8,
        retire_after_s: float = 3.0,
        max_retired_history: int = 1024,
        enforce_unique_in_tick: bool = True,
    ) -> None:
        self.max_slots = max(1, int(max_slots))
        self.session_id = str(session_id)
        self.next_obj_id = max(1, int(start_obj_id))
        self.min_active_obs = max(1, int(min_active_obs))
        self.dormant_after_ns = int(round(max(0.0, float(dormant_after_s)) * 1e9))
        self.retire_after_ns = int(round(max(0.1, float(retire_after_s)) * 1e9))
        self.enforce_unique_in_tick = bool(enforce_unique_in_tick)

        self.slot_gens: list[int] = [0] * self.max_slots
        self.slot_owner: list[int | None] = [None] * self.max_slots
        self.free_slots: deque[int] = deque(range(self.max_slots))
        self.records: dict[int, ObjectIdentityRecord] = {}
        self.source_map: dict[tuple[str, str], int] = {}
        self.retired_history: deque[ObjectIdentityRecord] = deque(
            maxlen=max(16, int(max_retired_history))
        )

        # Snapshot leases pin `(slot_idx, slot_gen)` across active/retired SceneSnapshots so slots are never
        # recycled underneath a concurrent reader or in-flight GPU work.
        self._pinned_slot_gens: dict[tuple[int, int], int] = {}
        self._awaiting_unpin_slots: set[int] = set()
        self.conflicts_detected: int = 0
        self.recycled_slots_count: int = 0
        self.retired_count: int = 0

    def is_slot_pinned(self, slot_idx: int, slot_gen: int | None = None) -> bool:
        g = self.slot_gens[slot_idx] if slot_gen is None else int(slot_gen)
        return self._pinned_slot_gens.get((int(slot_idx), g), 0) > 0

    def pin_slot_gens(self, pairs: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> None:
        for idx, gen in pairs:
            key = (int(idx), int(gen))
            self._pinned_slot_gens[key] = self._pinned_slot_gens.get(key, 0) + 1

    def unpin_slot_gens(self, pairs: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> None:
        for idx, gen in pairs:
            key = (int(idx), int(gen))
            cur = self._pinned_slot_gens.get(key, 0)
            if cur <= 1:
                self._pinned_slot_gens.pop(key, None)
                si = int(idx)
                if (
                    si in self._awaiting_unpin_slots
                    and self.slot_owner[si] is None
                    and self.slot_gens[si] == int(gen)
                ):
                    self._awaiting_unpin_slots.discard(si)
                    self.free_slots.append(si)
            else:
                self._pinned_slot_gens[key] = cur - 1

    def _allocate_slot(
        self, now_ts_ns: int, protected_obj_ids: set[int]
    ) -> tuple[int, ObjectIdentityRecord | None]:
        while self.free_slots:
            cand = self.free_slots.popleft()
            if self.slot_owner[cand] is not None:
                continue
            if self.is_slot_pinned(cand, self.slot_gens[cand]):
                self._awaiting_unpin_slots.add(cand)
                continue
            self.slot_gens[cand] += 1
            return cand, None

        # Deterministically evict lowest-priority unpinned slot (DORMANT > OCCLUDED > TENTATIVE > oldest ACTIVE).
        priority = {
            ObjectLifecycleState.DORMANT: 0,
            ObjectLifecycleState.OCCLUDED: 1,
            ObjectLifecycleState.TENTATIVE: 2,
            ObjectLifecycleState.ACTIVE: 3,
        }
        victims: list[tuple[int, int, int, ObjectIdentityRecord]] = []
        for oid, rec in self.records.items():
            if oid in protected_obj_ids:
                continue
            if self.is_slot_pinned(rec.slot_idx, rec.slot_gen):
                continue
            victims.append((priority.get(rec.lifecycle, 4), rec.last_seen_ts_ns, oid, rec))
        if not victims:
            raise IdentityCapacityError(
                f"DynamicIdentityRegistry capacity exhausted ({self.max_slots} slots, "
                f"pinned={len(self._pinned_slot_gens)}, protected={len(protected_obj_ids)})"
            )
        victims.sort(key=lambda item: (item[0], item[1], item[2]))
        victim = victims[0][3]
        slot = self._retire_record(victim, now_ts_ns, allow_free=False)
        self.recycled_slots_count += 1
        self.slot_gens[slot] += 1
        return slot, self.retired_history[-1]

    def _retire_record(
        self,
        rec: ObjectIdentityRecord,
        ts_ns: int,
        allow_free: bool = True,
    ) -> int:
        oid = rec.obj_id
        self.records.pop(oid, None)
        ns_key = (rec.session_id, rec.source_uid)
        if self.source_map.get(ns_key) == oid:
            self.source_map.pop(ns_key, None)
        slot = rec.slot_idx
        self.slot_owner[slot] = None
        retired = replace(
            rec,
            lifecycle=ObjectLifecycleState.RETIRED,
            retired_ts_ns=int(ts_ns),
        )
        self.retired_history.append(retired)
        self.retired_count += 1
        if allow_free:
            if self.is_slot_pinned(slot, rec.slot_gen):
                self._awaiting_unpin_slots.add(slot)
            else:
                self.free_slots.append(slot)
        return slot

    def observe_batch(
        self,
        source_uids: list[str] | tuple[str, ...],
        categories: list[str] | tuple[str, ...] | None,
        deformables: list[bool] | tuple[bool, ...],
        ts_ns: int,
        session_id: str | None = None,
        source_mode: str = "oracle_assisted",
        occlusion_states: dict[int, bool] | None = None,
    ) -> tuple[list[ObjectIdentityRecord], list[ObjectIdentityRecord]]:
        """Admit/update observed source tracks and update unseen/expired lifecycles.

        Returns `(observed_records, newly_retired_records)`.
        """
        sess = self.session_id if session_id is None else str(session_id)
        ts_i = int(ts_ns)
        cats = list(categories) if categories is not None else ["UNKNOWN"] * len(source_uids)

        seen_uids: set[str] = set()
        for uid in source_uids:
            u = str(uid)
            if u in seen_uids:
                self.conflicts_detected += 1
                if self.enforce_unique_in_tick:
                    raise IdentityConflictError(
                        f"Duplicate source_uid {u!r} observed in single update @ {ts_i}"
                    )
            seen_uids.add(u)

        # Protect any already-active IDs whose source_uid appears in this batch before allocating new slots.
        protected_oids: set[int] = set()
        for uid, def_flag in zip(source_uids, deformables):
            existing_oid = self.source_map.get((sess, str(uid)))
            if existing_oid is not None and existing_oid in self.records:
                rec0 = self.records[existing_oid]
                if rec0.deformable == bool(def_flag):
                    protected_oids.add(existing_oid)

        observed_records: list[ObjectIdentityRecord] = []
        observed_oids: set[int] = set()
        newly_retired: list[ObjectIdentityRecord] = []

        for uid_raw, cat_raw, def_raw in zip(source_uids, cats, deformables):
            uid = str(uid_raw)
            cat = str(cat_raw)
            deform = bool(def_raw)
            ns_key = (sess, uid)
            oid = self.source_map.get(ns_key)

            if oid is not None and oid in self.records:
                rec = self.records[oid]
                if rec.deformable != deform:
                    # Conflicting rigid/deformable assignment for an unretired source UID: retire old and allocate fresh ID.
                    self.conflicts_detected += 1
                    self._retire_record(rec, ts_i, allow_free=True)
                    newly_retired.append(
                        replace(rec, lifecycle=ObjectLifecycleState.RETIRED, retired_ts_ns=ts_i)
                    )
                    oid = None

            if oid is None or oid not in self.records:
                slot, evicted_rec = self._allocate_slot(ts_i, protected_oids)
                if evicted_rec is not None:
                    newly_retired.append(evicted_rec)
                oid = self.next_obj_id
                self.next_obj_id += 1
                init_state = (
                    ObjectLifecycleState.ACTIVE
                    if self.min_active_obs <= 1
                    else ObjectLifecycleState.TENTATIVE
                )
                rec = ObjectIdentityRecord(
                    obj_id=oid,
                    session_id=sess,
                    source_uid=uid,
                    category=cat,
                    deformable=deform,
                    slot_idx=slot,
                    slot_gen=self.slot_gens[slot],
                    lifecycle=init_state,
                    created_ts_ns=ts_i,
                    last_seen_ts_ns=ts_i,
                    obs_count=1,
                    missed_updates=0,
                    retired_ts_ns=None,
                    source_mode=source_mode,
                )
                self.slot_owner[slot] = oid
                self.records[oid] = rec
                self.source_map[ns_key] = oid
                protected_oids.add(oid)
            else:
                rec = self.records[oid]
                obs_cnt = rec.obs_count + 1
                next_state = (
                    ObjectLifecycleState.ACTIVE
                    if obs_cnt >= self.min_active_obs
                    else ObjectLifecycleState.TENTATIVE
                )
                rec = replace(
                    rec,
                    category=cat if cat != "UNKNOWN" else rec.category,
                    lifecycle=next_state,
                    last_seen_ts_ns=max(rec.last_seen_ts_ns, ts_i),
                    obs_count=obs_cnt,
                    missed_updates=0,
                    source_mode=source_mode,
                )
                self.records[oid] = rec

            observed_records.append(rec)
            observed_oids.add(oid)

        # Advance lifecycle state for unobserved records cleanly without touching active observed tracks.
        for oid in list(self.records.keys()):
            if oid in observed_oids:
                continue
            rec = self.records[oid]
            age_ns = ts_i - rec.last_seen_ts_ns
            retire_limit_ns = (
                min(self.retire_after_ns, 500_000_000) if rec.deformable else self.retire_after_ns
            )
            if age_ns >= retire_limit_ns:
                self._retire_record(rec, ts_i, allow_free=True)
                newly_retired.append(
                    replace(rec, lifecycle=ObjectLifecycleState.RETIRED, retired_ts_ns=ts_i)
                )
                continue
            is_occ = (
                bool(occlusion_states.get(oid, False)) if occlusion_states is not None else False
            )
            if is_occ and age_ns < retire_limit_ns:
                nxt_state = ObjectLifecycleState.OCCLUDED
            elif age_ns >= self.dormant_after_ns:
                nxt_state = ObjectLifecycleState.DORMANT
            elif rec.lifecycle == ObjectLifecycleState.ACTIVE:
                nxt_state = ObjectLifecycleState.OCCLUDED
            else:
                nxt_state = ObjectLifecycleState.DORMANT
            self.records[oid] = replace(
                rec, lifecycle=nxt_state, missed_updates=rec.missed_updates + 1
            )

        return observed_records, newly_retired

    def mark_occlusion_states(
        self, visibility_by_oid: dict[int, str], ts_ns: int | None = None
    ) -> list[ObjectIdentityRecord]:
        """Synchronize lifecycle state with visual OcclusionEvaluator (DEPARTED/EXPIRED triggers clean retirement)."""
        retired: list[ObjectIdentityRecord] = []
        now_ns = 0 if ts_ns is None else int(ts_ns)
        for oid, vstate in visibility_by_oid.items():
            rec = self.records.get(int(oid))
            if rec is None:
                continue
            if vstate == "EXPIRED":
                self._retire_record(rec, now_ns or rec.last_seen_ts_ns, allow_free=True)
                retired.append(
                    replace(
                        rec,
                        lifecycle=ObjectLifecycleState.RETIRED,
                        retired_ts_ns=now_ns or rec.last_seen_ts_ns,
                    )
                )
            elif (
                vstate in ("FULL_OCCLUDED", "PARTIAL_OCCLUDED")
                and rec.lifecycle == ObjectLifecycleState.ACTIVE
            ):
                self.records[int(oid)] = replace(rec, lifecycle=ObjectLifecycleState.OCCLUDED)
            elif vstate == "DEPARTED" and rec.lifecycle not in (ObjectLifecycleState.TENTATIVE,):
                self.records[int(oid)] = replace(rec, lifecycle=ObjectLifecycleState.DORMANT)
        return retired

    def active_slot_gens(self) -> tuple[tuple[int, int], ...]:
        """Return currently occupied `(slot_idx, slot_gen)` pairs so SceneSnapshots can pin them."""
        return tuple((r.slot_idx, r.slot_gen) for r in self.records.values())

    def get_by_source(
        self, source_uid: str, session_id: str | None = None
    ) -> ObjectIdentityRecord | None:
        sess = self.session_id if session_id is None else str(session_id)
        oid = self.source_map.get((sess, str(source_uid)))
        return None if oid is None else self.records.get(oid)

    def checkpoint(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "next_obj_id": self.next_obj_id,
            "slot_gens": list(self.slot_gens),
            "slot_owner": list(self.slot_owner),
            "free_slots": deque(self.free_slots),
            "records": dict(self.records),
            "source_map": dict(self.source_map),
            "retired_history": deque(self.retired_history, maxlen=self.retired_history.maxlen),
            "_awaiting_unpin_slots": set(self._awaiting_unpin_slots),
            "conflicts_detected": self.conflicts_detected,
            "recycled_slots_count": self.recycled_slots_count,
            "retired_count": self.retired_count,
        }

    def restore(self, ckpt: dict[str, Any]) -> None:
        self.session_id = str(ckpt["session_id"])
        self.next_obj_id = int(ckpt["next_obj_id"])
        self.slot_gens = list(ckpt["slot_gens"])
        self.slot_owner = list(ckpt["slot_owner"])
        self.free_slots = deque(ckpt["free_slots"])
        self.records = dict(ckpt["records"])
        self.source_map = dict(ckpt["source_map"])
        self.retired_history = deque(ckpt["retired_history"], maxlen=self.retired_history.maxlen)
        self._awaiting_unpin_slots = set(ckpt["_awaiting_unpin_slots"])
        self.conflicts_detected = int(ckpt["conflicts_detected"])
        self.recycled_slots_count = int(ckpt["recycled_slots_count"])
        self.retired_count = int(ckpt["retired_count"])
        # Reconcile any newly unpinned slots that freed while transaction ran
        for s in list(self._awaiting_unpin_slots):
            if self.slot_owner[s] is None and not self.is_slot_pinned(s, self.slot_gens[s]):
                self._awaiting_unpin_slots.discard(s)
                if s not in self.free_slots:
                    self.free_slots.append(s)

    def stats(self) -> dict[str, int]:
        counts = {st.value: 0 for st in ObjectLifecycleState}
        for rec in self.records.values():
            counts[rec.lifecycle.value] += 1
        counts["RETIRED"] = self.retired_count
        counts["active_records"] = len(self.records)
        counts["free_slots"] = len(self.free_slots)
        counts["pinned_slot_gens"] = len(self._pinned_slot_gens)
        counts["conflicts_detected"] = self.conflicts_detected
        counts["recycled_slots"] = self.recycled_slots_count
        return counts
