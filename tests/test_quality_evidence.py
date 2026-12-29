"""Adversarial render quality-10 evidence tests runnable without torch."""

import copy
from reality_view.evaluation.quality_evidence import soak_checks


def _valid():
    rows = [
        dict(
            seg=i,
            ticks=80,
            elapsed_s=t,
            post_alloc_mib=v,
            reserved_peak_mib=11000.0,
            residency_errors=0,
            identity_conflicts=0,
            causal_violations=0,
            conservation_ok=True,
        )
        for i, (t, v) in enumerate(((500.0, 37.0), (1000.0, 38.0), (1801.0, 37.0)))
    ]
    return dict(
        profile="balanced",
        mode="full",
        actual_minutes=30.02,
        segments=rows,
        segments_completed=3,
        total_ticks=240,
        first_post_alloc_mib=37.0,
        last_post_alloc_mib=37.0,
        max_post_alloc_mib=38.0,
        post_alloc_drift_mib=1.0,
        max_reserved_mib=11000.0,
        zero_residency_errors=True,
        zero_identity_conflicts=True,
        zero_causal_violations=True,
        world_integrity_verified=True,
        all_conservation_ok=True,
        spatial_verify=dict(
            all_checksums_verified=True,
            manifest_complete=True,
            conservation_ok=True,
            verified_points=4000000,
        ),
        dynamic_verify=dict(has_dynamic=True),
    )


def test_p11_soak_evidence_fails_closed():
    assert all(soak_checks(_valid()).values())
    assert not all(soak_checks({}).values())
    variants = []
    for key, value in (
        ("mode", "probe"),
        ("actual_minutes", float("nan")),
        ("actual_minutes", float("inf")),
        ("all_conservation_ok", "true"),
        ("segments_completed", 8),
        ("first_post_alloc_mib", 99.0),
    ):
        mut = _valid()
        mut[key] = value
        variants.append(mut)
    mut = _valid()
    mut["segments"][1]["post_alloc_mib"] = 455.0
    variants.append(mut)  # Hidden mid-run leak, even if first == last.
    mut = _valid()
    mut["segments"][1].pop("causal_violations")
    variants.append(mut)
    mut = _valid()
    mut["segments"][1]["conservation_ok"] = False
    variants.append(mut)
    mut = _valid()
    mut["spatial_verify"]["conservation_ok"] = False
    variants.append(mut)
    for evidence in variants:
        assert not all(soak_checks(evidence).values()), evidence


if __name__ == "__main__":
    test_p11_soak_evidence_fails_closed()
    print("test_p11_soak_evidence_fails_closed: PASS (10 adversarial mutations)")
