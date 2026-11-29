"""S6: S5 attribution and the extraction registry on the simulated room scenes (stub STT, fast).

Ground-truth tracks are injected for every scene source (talkers and the piano) through the
production ``TrackOverlapSpeechTrackAttributor``; every extraction method then runs through
``SpeechUtterancePipeline.process_utterance_rows``. Attribution is deterministic given the
injected tracks, so its accuracy is ratcheted; WER needs Moonshine (test_speech_sim_transcripts).
"""

from __future__ import annotations

import pytest

from minimappr.core.speech_contracts import AttributionTier

from minimappr.sim.speech_scenario_chain import (
    ATTRIBUTION_MODE_NODE_BEARING,
    ATTRIBUTION_MODE_NODE_ONLY,
    ATTRIBUTION_MODE_TRACK_POSITION,
    ATTRIBUTION_MODES,
    EXTRACTION_METHODS,
)
from minimappr.sim.speech_scenario_measurement import STEERED_EXTRACTION_METHODS
from minimappr.sim.speech_scenario_scenes import ROOM_SPEECH_SCENE_IDS
from tests.speech_sim_test_support import measured_scene_condition, print_condition_table

DIRECTION_UNAVAILABLE_COUNTER = "extraction_failures_SpeechExtractionDirectionUnavailableError"


def _condition(scene_id: str) -> dict:
    return measured_scene_condition(scene_id, modes=ATTRIBUTION_MODES, methods=EXTRACTION_METHODS)


@pytest.mark.parametrize("scene_id", ROOM_SPEECH_SCENE_IDS)
def test_every_attribution_carries_the_injected_tier(scene_id: str) -> None:
    condition = _condition(scene_id)
    print_condition_table(condition)
    for method in EXTRACTION_METHODS:
        for mode in (ATTRIBUTION_MODE_TRACK_POSITION, ATTRIBUTION_MODE_NODE_BEARING):
            entry = condition["passes"][f"{mode}/{method}"]
            attribution = entry["attribution"]
            # A music-only utterance overlaps only the piano (no speech category): node_only, no track.
            no_track = entry["counters"]["attribution"].get("tier_node_only_no_track", 0)
            assert set(attribution["tier_counts"]) - {AttributionTier.NODE_ONLY.value} == {mode}, attribution
            assert attribution["tier_counts"].get(AttributionTier.NODE_ONLY.value, 0) == no_track, (attribution, entry["counters"])
        node_only = condition["passes"][f"{ATTRIBUTION_MODE_NODE_ONLY}/{method}"]
        assert node_only["counters"]["attribution"].get("tier_node_only_no_track", 0) >= 1, node_only


@pytest.mark.parametrize("scene_id", ROOM_SPEECH_SCENE_IDS)
def test_primary_attribution_names_the_dominant_talker(scene_id: str) -> None:
    """Ratchet: with ground-truth tracks the strongest-overlap track is the talker speaking most."""
    condition = _condition(scene_id)
    for mode in (ATTRIBUTION_MODE_TRACK_POSITION, ATTRIBUTION_MODE_NODE_BEARING):
        attribution = condition["passes"][f"{mode}/clearest_channel"]["attribution"]
        assert attribution["primary_attribution_accuracy"] == 1.0, attribution


def test_overlapping_talkers_fan_out_to_both_talker_tracks() -> None:
    """Two talkers in one utterance -> one attribution (row) per talker, all of them correct."""
    attribution = _condition("room_two_talkers")["passes"][f"{ATTRIBUTION_MODE_TRACK_POSITION}/lcmv_beam"]["attribution"]
    assert attribution["attribution_accuracy"] == 1.0, attribution
    assert attribution["attributions_to_non_talker_track"] == 0, attribution
    assert attribution["attributions_with_track"] > attribution["utterances"], attribution


@pytest.mark.parametrize("scene_id", ROOM_SPEECH_SCENE_IDS)
def test_steered_extraction_runs_for_directional_tiers_and_refuses_node_only(scene_id: str) -> None:
    condition = _condition(scene_id)
    for method in EXTRACTION_METHODS:
        for mode in (ATTRIBUTION_MODE_TRACK_POSITION, ATTRIBUTION_MODE_NODE_BEARING):
            entry_counters = condition["passes"][f"{mode}/{method}"]["counters"]
            counters = entry_counters["pipeline"]
            # Only no-track (music-only) utterances may refuse steering, and only for steered methods.
            allowed = entry_counters["attribution"].get("tier_node_only_no_track", 0) if method in STEERED_EXTRACTION_METHODS else 0
            assert counters.get("extraction_failures", 0) == counters.get(DIRECTION_UNAVAILABLE_COUNTER, 0) <= allowed, (
                mode, method, counters
            )
            assert counters.get("transcripts_stored", 0) >= 1, (mode, method, counters)
    for method in STEERED_EXTRACTION_METHODS:
        node_only = condition["passes"][f"{ATTRIBUTION_MODE_NODE_ONLY}/{method}"]
        assert node_only["not_applicable"] and node_only["rows"] == 0
        assert node_only["counters"]["pipeline"][DIRECTION_UNAVAILABLE_COUNTER] >= 1, node_only


def test_no_speech_is_attributed_to_the_piano_track() -> None:
    """The piano track (category ``music``) overlaps the talker ~70% but cannot carry speech:
    S5 makes it a non-speech interferer (nulled, no row)."""
    attribution = _condition("room_talker_and_music")["passes"][f"{ATTRIBUTION_MODE_TRACK_POSITION}/clearest_channel"]["attribution"]
    print(f"\nroom_talker_and_music attribution: {attribution}")
    assert attribution["attributions_to_non_talker_track"] == 0, attribution
