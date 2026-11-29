"""Wave 2 gate instrumentation: the drone gate's fix-rate scoring and
classification-backlog recorder, and the ladder's node-spacing variant."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from minimappr.sim.drone_flyby_fix_rate import sidecar_fix_rate_metrics, sidecar_fix_times_ns
from minimappr.sim.long_range_ladder_config import LongRangeLadderGateConfig, node_spacing_variant_config
from minimappr.sim.pipeline_load_recorder import PipelineLoadRecorder

NS = 1_000_000_000


def _manifest(solve_id: str, centre_s: float, attempt_kind: str) -> dict:
    return {
        "manifest_type": "localization_result",
        "localization": {
            "solve_provenance": {
                "solve_id": solve_id,
                "attempt_kind": attempt_kind,
                "window_center_time_ns": int(centre_s * NS),
            }
        },
    }


def test_fix_rate_counts_event_and_cadence_fixes_once_per_solve() -> None:
    manifests = [
        _manifest("a", 10.0, "event_trigger_absolute_rms"),
        _manifest("a", 10.0, "event_trigger_absolute_rms"),  # the same solve twice (a render)
        _manifest("b", 10.5, "continuous_source_cadence"),
        _manifest("c", 11.0, "continuous_source_cadence"),
        _manifest("d", 11.2, "scheduled_classifier_render"),
        _manifest("e", 30.0, "continuous_source_cadence"),  # outside the audible window
    ]
    assert sidecar_fix_times_ns(manifests) == [10 * NS, int(10.5 * NS), 11 * NS, 30 * NS]
    metrics = sidecar_fix_rate_metrics(manifests, audible_start_ns=9 * NS, audible_end_ns=12 * NS, cadence_seconds=0.5)
    assert metrics["sidecar_audible_fix_count"] == 3.0
    assert metrics["sidecar_audible_median_fix_interval_seconds"] == pytest.approx(0.5)
    assert metrics["sidecar_audible_fixes_per_cadence"] == pytest.approx(3 * 0.5 / 3.0)


class _Response:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class _Client:
    def __init__(self, depths: list[int]) -> None:
        self._depths = iter(depths)
        self.app = SimpleNamespace(state=SimpleNamespace(settings=SimpleNamespace(ingest_backend="python")))

    def get(self, path: str) -> _Response:
        depth = next(self._depths, None)
        if depth is None:
            return _Response(503, {})
        return _Response(
            200,
            {
                "queue": {"classification_depth": depth},
                "metrics": {
                    "classification_stage_in": 4,
                    "classification_stage_out": 3,
                    "localization_stage_in": 9,
                    "classification_drops_by_reason": {"queue_full": 2},
                },
            },
        )


def test_the_load_recorder_keeps_the_peak_depth_and_skips_failed_reads() -> None:
    recorder = PipelineLoadRecorder(sample_interval_seconds=0.0)
    client = _Client([1, 5, 2])
    recorder.on_app_started(client, None)
    for _ in range(3):
        recorder.on_upload_posted(None, None)
    recorder.on_replay_finished(client)  # the client has no more answers: a failed read
    metrics = recorder.load.as_metrics()
    assert metrics["pipeline_load_peak_classification_queue_depth"] == 5.0
    assert metrics["pipeline_load_localization_stage_in"] == 9.0
    assert metrics["pipeline_load_classification_drops"] == 2.0
    assert recorder.load.failed_reads == 1


def test_the_node_spacing_variant_keeps_its_own_scenario_name() -> None:
    variant = node_spacing_variant_config(LongRangeLadderGateConfig(), 1200.0)
    assert variant.scene.node_triangle_side_m == 1200.0
    assert variant.scenario_name == "ladder_full_triangle_1200m"
    with pytest.raises(ValueError):
        node_spacing_variant_config(LongRangeLadderGateConfig(), 0.0)
