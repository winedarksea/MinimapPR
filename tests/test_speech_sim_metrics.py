"""S6 scoring primitives (no models, no simulator): span arithmetic, coverage, WER with the
trimmed-clip prefix alignment, voiced-span ground truth and ground-truth track activity."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from minimappr.sim.speech_scenario_chain import GroundTruthTrackActivitySource, track_id_for_source
from minimappr.sim.speech_scenario_metrics import coverage_fraction, merged_spans, overlap_seconds, word_error_rate
from minimappr.sim.speech_scenario_scenes import SceneSource, SpeechSceneGroundTruthConfig, voiced_spans_of_clip

NS = 1_000_000_000


def test_span_union_and_overlap() -> None:
    assert merged_spans([(3.0, 4.0), (0.0, 1.0), (0.5, 2.0)]) == [(0.0, 2.0), (3.0, 4.0)]
    assert overlap_seconds([(0.0, 2.0), (3.0, 4.0)], [(1.0, 3.5)]) == pytest.approx(1.5)
    assert coverage_fraction([(0.0, 2.0), (3.0, 4.0)], [(1.0, 3.5)]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        coverage_fraction([], [(0.0, 1.0)])


def test_word_error_rate_normalises_case_punctuation_and_apostrophes() -> None:
    result = word_error_rate("I wandered, o'er vales!", "i wandered oer vales")
    assert result.rate == 0.0 and result.reference_words_used == 4


def test_word_error_rate_counts_substitutions_insertions_deletions() -> None:
    assert word_error_rate("a b c d", "a x c").edits == 2
    assert word_error_rate("a b", "a b c d").rate == pytest.approx(1.0)


def test_prefix_alignment_scores_only_the_spoken_part_of_a_trimmed_clip() -> None:
    reference = "one two three four five six seven eight"
    full = word_error_rate(reference, "one two three four")
    prefix = word_error_rate(reference, "one two three four", allow_reference_prefix=True)
    assert full.rate == pytest.approx(0.5)
    assert prefix.rate == 0.0 and prefix.reference_words_used == 4 and prefix.reference_words_total == 8
    # A wrong word inside the spoken prefix still counts.
    assert word_error_rate(reference, "one two tree four", allow_reference_prefix=True).rate == pytest.approx(0.25)


def test_voiced_spans_follow_the_clip_energy() -> None:
    rate = 16_000
    clip = np.zeros(rate * 2, dtype=np.float32)
    clip[int(0.5 * rate) : int(1.2 * rate)] = 0.3 * np.sin(np.arange(int(0.7 * rate)) * 0.3)
    clip[int(1.5 * rate) : int(1.5 * rate) + 160] = 0.3  # one 10 ms click: shorter than the minimum run
    (start, end), = voiced_spans_of_clip(clip, rate, SpeechSceneGroundTruthConfig())
    assert start == pytest.approx(0.5, abs=0.02) and end == pytest.approx(1.2, abs=0.02)


def test_ground_truth_activity_merges_talker_pauses_and_tags_geometry() -> None:
    talker = SceneSource("talker_a", "speech", (1.0, 1.0, 1.5), 0.0, 9.0, voiced_spans_s=((1.0, 2.0), (3.0, 4.0), (8.5, 9.0)))
    piano = SceneSource("piano", "music", (-1.0, -1.0, 1.0), 0.5, 6.0)
    base_ns = 100 * NS
    source = GroundTruthTrackActivitySource(sources=(talker, piano), scene_start_ns=base_ns, activity_merge_gap_seconds=3.0, positioned=False)
    found = asyncio.run(source.candidates(node_id="tetra-a", start_ns=base_ns + int(0.6 * NS), end_ns=base_ns + int(0.8 * NS)))
    assert [candidate.track_id for candidate in found] == [track_id_for_source("piano")]
    talker_candidate = next(
        candidate
        for candidate in asyncio.run(source.candidates(node_id="tetra-a", start_ns=base_ns + 3 * NS, end_ns=base_ns + 5 * NS))
        if candidate.track_id == track_id_for_source("talker_a")
    )
    # 1-2 and 3-4 merge (gap 1 s < 3 s); 8.5-9 stays separate (gap 4.5 s).
    assert [(i.start_ns - base_ns, i.end_ns - base_ns) for i in talker_candidate.activity_intervals] == [(1 * NS, 4 * NS), (int(8.5 * NS), 9 * NS)]
    assert talker_candidate.position_site_m is None and talker_candidate.bearing_ray_point_site_m == (1.0, 1.0, 1.5)
