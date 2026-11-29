"""S6: WER and confidence per extraction method on the simulated room scenes (Moonshine; skipped
when the snapshot is absent). Reported, not gated: WER here moves by +-0.3 between VAD gain
conditions and methods (one reverberant utterance re-segmented changes Moonshine's whole
output), so only the result contract is asserted. The printed table is the measurement; the
full sweep is ``scripts/measure_speech_scenarios.py``.
"""

from __future__ import annotations

import pytest

from minimappr.sim.speech_scenario_chain import ATTRIBUTION_MODE_NODE_ONLY, ATTRIBUTION_MODE_TRACK_POSITION, EXTRACTION_METHODS
from minimappr.sim.speech_scenario_measurement import PROPOSED_VAD_INPUT_GAIN_DB, STEERED_EXTRACTION_METHODS
from minimappr.sim.speech_scenario_scenes import ROOM_SPEECH_SCENE_IDS
from tests.speech_sim_test_support import measured_scene_condition, print_condition_table

REPORTED_MODES = (ATTRIBUTION_MODE_TRACK_POSITION, ATTRIBUTION_MODE_NODE_ONLY)


@pytest.mark.parametrize("scene_id", ROOM_SPEECH_SCENE_IDS)
def test_wer_and_confidence_reported_per_extraction_method(scene_id: str) -> None:
    condition = measured_scene_condition(
        scene_id, PROPOSED_VAD_INPUT_GAIN_DB, modes=REPORTED_MODES, methods=EXTRACTION_METHODS, with_moonshine=True
    )
    print_condition_table(condition)
    for talker_id, dry in condition["_scene_report"]["dry_clip_stt"].items():
        assert 0.0 <= dry["wer"] and 0.0 < dry["confidence"] <= 1.0, (talker_id, dry)
    for key, entry in condition["passes"].items():
        if entry.get("not_applicable"):
            assert key.split("/")[1] in STEERED_EXTRACTION_METHODS
            continue
        transcripts = entry["transcripts"]
        assert 0.0 < transcripts["mean_confidence"] <= 1.0, (key, transcripts)
        for talker_id, talker in transcripts["talkers"].items():
            assert talker["rows"] >= 1, (key, talker_id, talker)
            assert talker["wer"] >= 0.0 and talker["hypothesis"].strip(), (key, talker_id, talker)
