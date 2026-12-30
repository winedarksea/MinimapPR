"""Plan 5B: per-reason detection funnel counters.

The reason vocabulary is shared with the Rust sidecar
(``tests/fixtures/detection_funnel_reason_vocabulary.json``, also read by
``dsp_detection_funnel_counters_tests.rs``); Python direct ingest counts its
trigger stage through ``FusionNode.ingest``; and one funnel view reads either
backend's counters.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.core.detection_funnel_view import build_detection_funnel_view, merge_reason_counts
from minimappr.core.ingest_relative_trigger import NoiseFloorRelativeTrigger
from minimappr.core.ingest_trigger_funnel_counters import (
    TRIGGER_OPENED_KINDS,
    IngestTriggerFunnelCounters,
    TriggerRejectionReason,
    frame_trigger_rejection_reason,
)
from minimappr.config import Settings
from tests.test_wave2_integration_wiring import QUIET_NOISE_RMS, _fusion, _ingest, _noise, _shared_sound

pytestmark = pytest.mark.parity

VOCABULARY_PATH = Path(__file__).parent / "fixtures" / "detection_funnel_reason_vocabulary.json"
# ~2.6 s of 64 ms frames: past the relative floor's 1 s warm-up.
QUIET_FRAMES = 40
LOUD_CALL_GAIN = 20.0


def _python_strings(section: str) -> set[str]:
    vocabulary = json.loads(VOCABULARY_PATH.read_text())
    return {name for name, backends in vocabulary[section].items() if "python" in backends}


def test_python_reason_strings_are_the_shared_vocabulary() -> None:
    assert {str(reason) for reason in TriggerRejectionReason} == _python_strings("trigger_rejection_reasons")
    assert {str(kind) for kind in TRIGGER_OPENED_KINDS} == _python_strings("trigger_opened_kinds")


def test_rejection_reason_follows_gate_order() -> None:
    def reason(**overrides) -> TriggerRejectionReason:
        decision = {"buffer_uses_receipt_time": False, "broadband_level_open": False, "relative_trigger_warming_up": False}
        return frame_trigger_rejection_reason(**{**decision, **overrides})

    assert reason() is TriggerRejectionReason.BELOW_GATE
    assert reason(relative_trigger_warming_up=True) is TriggerRejectionReason.RELATIVE_TRIGGER_WARM_UP
    assert reason(broadband_level_open=True) is TriggerRejectionReason.SAME_EVENT
    assert (
        reason(buffer_uses_receipt_time=True, broadband_level_open=True)
        is TriggerRejectionReason.RECEIPT_TIME_BUFFER
    )


def test_relative_floor_warm_up_matches_the_sidecar_semantics() -> None:
    # Same sequence as the Rust core test: 4 x 0.25 s frames are judged warming up.
    trigger = NoiseFloorRelativeTrigger(Settings().relative_trigger_config())
    frame_seconds = 0.25
    for _ in range(4):
        assert trigger.is_warming_up("n")
        assert not trigger.observe("n", 1e-4, frame_seconds)
    assert not trigger.is_warming_up("n")
    assert trigger.observe("n", 1e-2, frame_seconds)
    trigger.forget_node("n")
    assert trigger.is_warming_up("n")


def test_counters_reject_a_non_trigger_kind_and_snapshot_like_the_sidecar() -> None:
    counters = IngestTriggerFunnelCounters()
    counters.record_trigger_opened("event_trigger_impulse")
    counters.record_trigger_rejected(TriggerRejectionReason.SAME_EVENT)
    with pytest.raises(ValueError):
        counters.record_trigger_opened("scheduled_classifier_render")
    assert counters.snapshot() == {
        "triggers_opened_by_kind": {"event_trigger_impulse": 1},
        "trigger_rejections_by_reason": {"same_event": 1},
    }


async def test_python_ingest_counts_every_frame_in_the_trigger_funnel(tmp_path: Path) -> None:
    fusion, storage = await _fusion(tmp_path, trigger_noise_floor_relative_enabled=True, trigger_rms=1.0)
    try:
        for frame_index in range(QUIET_FRAMES):
            await _ingest(fusion, frame_index, _noise(frame_index, QUIET_NOISE_RMS))
        call = _shared_sound(QUIET_FRAMES, LOUD_CALL_GAIN * QUIET_NOISE_RMS)
        assert (await _ingest(fusion, QUIET_FRAMES, call)).triggered is True
        assert (await _ingest(fusion, QUIET_FRAMES + 1, call)).triggered is False
        funnel = fusion._ingest_processor.trigger_funnel_snapshot()
    finally:
        await storage.close()
    assert funnel["triggers_opened_by_kind"] == {"event_trigger_noise_floor_relative": 1}
    rejections = funnel["trigger_rejections_by_reason"]
    assert rejections["relative_trigger_warm_up"] > 0
    assert rejections["below_gate"] > 0
    assert rejections["same_event"] == 1
    assert sum(rejections.values()) + 1 == QUIET_FRAMES + 2


def test_merge_sums_shared_reason_keys_and_skips_malformed_maps() -> None:
    assert merge_reason_counts({"no_window": 2, "a": 1}, None, {"no_window": 1}, "junk") == {"a": 1, "no_window": 3}


SIDECAR_STATUS = {
    "localization_coverage_wait_stop_reasons": {"stalled": 2},
    "detection_funnel": {
        "triggers_opened_by_kind": {"event_trigger_noise_floor_relative": 3},
        "trigger_rejections_by_reason": {"below_gate": 40, "same_event": 5},
        "localization_solves_attempted": 4,
        "localization_solves_usable": 3,
        "localization_drops_by_reason": {"srp_phat_degraded_low_energy": 1},
        "classification_drops_by_reason": {"backlog_shed": 2},
    },
}
FUSION_METRICS = {
    "triggers_dropped_queue_full": 0,
    "localization_drops_by_reason": {"position_out_of_range": 1},
    "classification_drops_by_reason": {"empty_classification": 6},
    "rules_drops_by_reason": {"suppressed_by_zone": 1},
}


def test_rust_view_takes_trigger_and_solve_from_the_sidecar_and_downstream_from_python() -> None:
    view = build_detection_funnel_view(
        active_pipeline="rust",
        fusion_metrics=FUSION_METRICS,
        python_trigger_funnel={"triggers_opened_by_kind": {"event_trigger_absolute_rms": 99}},
        sidecar_dsp_status=SIDECAR_STATUS,
    )
    assert view["trigger"]["counted_by"] == "rust_sidecar"
    assert view["trigger"]["triggers_opened_by_kind"] == {"event_trigger_noise_floor_relative": 3}
    assert view["trigger"]["trigger_rejections_by_reason"] == {"below_gate": 40, "same_event": 5}
    assert (view["localization"]["solves_attempted"], view["localization"]["solves_usable"]) == (4, 3)
    assert view["localization"]["drops_by_reason"] == {
        "position_out_of_range": 1,
        "srp_phat_degraded_low_energy": 1,
    }
    assert view["localization"]["coverage_wait_stop_reasons"] == {"stalled": 2}
    assert view["classification"]["drops_by_reason"] == {"backlog_shed": 2, "empty_classification": 6}
    assert view["rules"]["drops_by_reason"] == {"suppressed_by_zone": 1}


def test_python_view_ignores_a_stale_sidecar_status() -> None:
    view = build_detection_funnel_view(
        active_pipeline="python",
        fusion_metrics=FUSION_METRICS,
        python_trigger_funnel={
            "triggers_opened_by_kind": {"event_trigger_absolute_rms": 2},
            "trigger_rejections_by_reason": {"below_gate": 10},
        },
        sidecar_dsp_status=SIDECAR_STATUS,
    )
    assert view["trigger"]["counted_by"] == "python_ingest"
    assert view["trigger"]["triggers_opened_by_kind"] == {"event_trigger_absolute_rms": 2}
    assert view["localization"]["solves_attempted"] is None
    assert view["localization"]["drops_by_reason"] == {"position_out_of_range": 1}
    assert view["classification"]["drops_by_reason"] == {"empty_classification": 6}
