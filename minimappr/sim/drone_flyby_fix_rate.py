"""Fix rate of a flyby replay against the continuous-source cadence
(Wave 2 integration: flip bar "fix rate equals cadence").

Rust sidecar: every ``localization_result`` manifest whose provenance says
an event trigger or a cadence solve opened it (scheduled renders excluded),
one per ``solve_id``, timed by its window centre; the median gap between
consecutive fixes inside the audible window is the fix interval. Python
direct ingest exposes no per-solve record (cadence fixes are not classified,
so they store no detection): its fix count is the pipeline's localization
stage input over the run (``PipelineLoadRecorder``), so only a rate over the
whole replay is reported there.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from minimappr.api.rust_localization_solve_contract import EVENT_TRIGGERED_ATTEMPT_KINDS, SolveAttemptKind

LOCALIZATION_RESULT_MANIFEST_TYPE = "localization_result"
FIX_ATTEMPT_KIND_VALUES = frozenset(
    {*(str(kind.value) for kind in EVENT_TRIGGERED_ATTEMPT_KINDS), SolveAttemptKind.CONTINUOUS_SOURCE_CADENCE.value}
)
NANOSECONDS_PER_SECOND = 1_000_000_000


def _solve_provenance(manifest: dict) -> dict:
    return (manifest.get("localization") or {}).get("solve_provenance") or {}


def sidecar_fix_times_ns(manifests: Sequence[dict]) -> list[int]:
    """Window centres of event/cadence fixes, one per solve, sorted."""
    centre_by_solve_id: dict[str, int] = {}
    for manifest in manifests:
        if manifest.get("manifest_type") != LOCALIZATION_RESULT_MANIFEST_TYPE:
            continue
        provenance = _solve_provenance(manifest)
        if str(provenance.get("attempt_kind") or "") not in FIX_ATTEMPT_KIND_VALUES:
            continue
        centre_ns = provenance.get("window_center_time_ns")
        solve_id = provenance.get("solve_id")
        if not isinstance(centre_ns, int) or not isinstance(solve_id, str):
            continue
        centre_by_solve_id.setdefault(solve_id, centre_ns)
    return sorted(centre_by_solve_id.values())


def sidecar_fix_rate_metrics(
    manifests: Sequence[dict], *, audible_start_ns: int, audible_end_ns: int, cadence_seconds: float
) -> dict[str, float]:
    """Fix count / median interval inside the audible window (replay clock)."""
    fixes = [time_ns for time_ns in sidecar_fix_times_ns(manifests) if audible_start_ns <= time_ns <= audible_end_ns]
    cadence_fixes = sum(
        1
        for manifest in manifests
        if manifest.get("manifest_type") == LOCALIZATION_RESULT_MANIFEST_TYPE
        and _solve_provenance(manifest).get("attempt_kind") == SolveAttemptKind.CONTINUOUS_SOURCE_CADENCE.value
    )
    audible_seconds = max(0.0, (audible_end_ns - audible_start_ns) / NANOSECONDS_PER_SECOND)
    metrics = {
        "sidecar_audible_fix_count": float(len(fixes)),
        "sidecar_cadence_manifest_count": float(cadence_fixes),
        "sidecar_audible_fixes_per_cadence": (
            float(len(fixes)) * cadence_seconds / audible_seconds if audible_seconds > 0.0 else 0.0
        ),
    }
    if len(fixes) >= 2:
        metrics["sidecar_audible_median_fix_interval_seconds"] = float(
            np.median(np.diff(fixes)) / NANOSECONDS_PER_SECOND
        )
    return metrics
