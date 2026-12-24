"""Must-null sources of the LCMV extractor: first claim on the nulls, and
``every_output_frame_nulled_source_ids`` names a source only when its null really
held in every frame that reaches the output samples (a privacy guarantee for speech)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from minimappr.object_render.extractor_tuning import LcmvExtractorTuning
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.rust_sidecar_extractor_wire import stem_summary_from_wire
from minimappr.object_render.types import DroppedNullReason, ExtractionReport, ExtractionResult, StemExtractionSummary
from minimappr.recording_render.time_chunked_extraction import TimeChunkedExtractionConfig, TimeChunkedMultiSourceExtractor
from tests.object_render_simulation import (
    CENTRED_POSITIONS_M,
    MICROPHONE_POSITIONS_M,
    NODE_ID,
    SAMPLE_RATE_HZ,
    START_TIME_NS,
    extraction_config,
    static_trajectory,
)

DISTANCE_M = 3.0
CLIP_S = 1.0
WHOLE_CLIP = [(0.0, CLIP_S)]
VOICED = [(0.3, 0.7)]
MUST_NULL = frozenset({"z"})
ACTIVITY_FADE_S = extraction_config().activity_fade_ms / 1000.0
# Less than the 16 ms of padding in front of the first real sample.
PADDING_REACH_S = 0.005


def _source(source_id, azimuth_deg, spans=WHOLE_CLIP, elevation_deg=0.0):
    return static_trajectory(source_id, azimuth_deg, elevation_deg, DISTANCE_M, spans)


def _arguments(trajectories, *, microphones=MICROPHONE_POSITIONS_M, sample_count=int(CLIP_S * SAMPLE_RATE_HZ)):
    signals = 0.01 * np.random.default_rng(1).standard_normal((microphones.shape[0], sample_count))
    return dict(
        node_id=NODE_ID,
        microphone_signals=signals.astype(np.float32),
        sample_rate_hz=SAMPLE_RATE_HZ,
        start_time_ns=START_TIME_NS,
        microphone_positions_node_local_m=microphones,
        trajectories=tuple(trajectories),
    )


def _target_stem(trajectories, *, must_null=MUST_NULL, tuning=None, config=None, **scene) -> StemExtractionSummary:
    extractor = LcmvMultiSourceExtractor(config or extraction_config(), tuning)
    result = extractor.extract(**_arguments(trajectories, **scene), must_null_source_ids=must_null)
    summary = result.report.stems[0]
    assert result.stems[0].every_output_frame_nulled_source_ids == summary.every_output_frame_nulled_source_ids
    return summary


def test_must_null_source_takes_a_null_from_a_better_ranked_source() -> None:
    # Different elevations: the 5 cm tetra cannot keep one of four same-height sources and null three.
    sources = [
        _source("t", 0.0, VOICED),
        _source("a", 60.0, elevation_deg=30.0),
        _source("b", 170.0, elevation_deg=35.0),
        _source("c", -60.0, elevation_deg=-25.0),
        _source("z", -120.0),
    ]
    by_rank = _target_stem(sources, must_null=frozenset())
    assert by_rank.nulled_source_ids == ("a", "b", "c") == by_rank.every_output_frame_nulled_source_ids
    prioritised = _target_stem(sources)
    assert prioritised.every_output_frame_nulled_source_ids == ("z", "a", "b")
    assert [(drop.interferer_source_id, drop.reason) for drop in prioritised.dropped_nulls] == [
        ("c", DroppedNullReason.NULL_BUDGET_EXCEEDED)
    ]


def test_source_nulled_in_some_frames_only_is_not_an_every_frame_null() -> None:
    stem = _target_stem([_source("t", 0.0, VOICED), _source("z", 90.0, [(0.0, 0.5)])], must_null=frozenset())
    assert stem.nulled_source_ids == ("z",)
    assert stem.every_output_frame_nulled_source_ids == ()


def test_must_null_source_is_nulled_through_gaps_in_its_activity() -> None:
    stem = _target_stem([_source("t", 0.0, VOICED), _source("z", 90.0, [(0.4, 0.45)])])
    assert stem.every_output_frame_nulled_source_ids == ("z",)


@pytest.mark.parametrize(("separation_deg", "is_nulled"), [(19.0, False), (21.0, True)])
def test_must_null_source_near_the_target_is_not_nulled(separation_deg: float, is_nulled: bool) -> None:
    """Close to the target, a small direction error leaves the talker audible: the row must drop."""
    sources = [_source("t", 0.0, VOICED), _source("z", separation_deg)]
    stem = _target_stem(sources)
    assert stem.every_output_frame_nulled_source_ids == (("z",) if is_nulled else ())
    assert [drop.reason for drop in stem.dropped_nulls] == ([] if is_nulled else [DroppedNullReason.TOO_CLOSE_TO_TARGET])
    # Ordinary interferers keep the smaller limit: a weak null is still better than none.
    assert _target_stem(sources, must_null=frozenset()).nulled_source_ids == ("z",)


def test_must_null_source_passing_the_target_is_not_an_every_frame_null() -> None:
    static = _source("z", 90.0)
    crossing = replace(
        static,
        samples=tuple(
            replace(static.samples[0], time_ns=START_TIME_NS + int(time_s * 1e9), node_local_azimuth_deg=azimuth)
            for time_s, azimuth in ((0.0, 60.0), (CLIP_S, -60.0))
        ),
    )
    stem = _target_stem([_source("t", 0.0, VOICED), crossing])
    assert stem.nulled_source_ids == ("z",)
    assert stem.every_output_frame_nulled_source_ids == ()
    assert stem.dropped_nulls[0].reason is DroppedNullReason.TOO_CLOSE_TO_TARGET


def test_null_the_array_cannot_form_is_not_reported() -> None:
    # A planar array hears a source and its mirror image identically: 60 deg apart, so the
    # separation check passes, but no weights can keep one and null the other.
    planar = CENTRED_POSITIONS_M.copy()
    planar[:, 2] = 0.0
    sources = [_source("t", 0.0, VOICED, elevation_deg=30.0), _source("z", 0.0, elevation_deg=-30.0)]
    try:
        stem = _target_stem(sources, microphones=planar)
    except RuntimeError as error:  # an exactly singular solve refuses the clip, which is as safe
        assert "singular" in str(error)
    else:
        assert stem.nulled_source_ids == ("z",)
        assert stem.every_output_frame_nulled_source_ids == ()


def test_three_microphones_leave_the_must_null_source_its_null() -> None:
    # Two nulls is all three capsules allow; a third constraint would break every null.
    sources = [_source("t", 0.0, VOICED), _source("a", 70.0), _source("b", 140.0), _source("z", -110.0)]
    stem = _target_stem(sources, microphones=MICROPHONE_POSITIONS_M[:3])
    assert stem.every_output_frame_nulled_source_ids == ("z", "a")


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({"tuning": LcmvExtractorTuning(explicit_null_min_frequency_hz=SAMPLE_RATE_HZ)}, id="no_bin_takes_a_null"),
        pytest.param({"config": extraction_config(max_nulls=0)}, id="no_null_budget"),
    ],
)
def test_null_that_is_never_applied_is_not_reported(arguments) -> None:
    stem = _target_stem([_source("t", 0.0, VOICED), _source("z", 90.0)], **arguments)
    assert stem.every_output_frame_nulled_source_ids == ()


def test_target_active_only_in_the_padding_reports_no_null() -> None:
    # Even its fade ends before the clip starts, though the first STFT frames reach back over it.
    target_end_s = -(ACTIVITY_FADE_S + PADDING_REACH_S)
    stem = _target_stem([_source("t", 0.0, [(-1.0, target_end_s)]), _source("z", 90.0)])
    assert stem.contributing_output_frame_count == 0
    assert stem.every_output_frame_nulled_source_ids == ()


@pytest.mark.parametrize("sample_count_offset", [-1, 0, 1, 2])
def test_target_reaching_past_both_clip_edges_keeps_the_must_null(sample_count_offset: int) -> None:
    sample_count = 100 * extraction_config().stft_hop + sample_count_offset
    # "z" is known active only up to a sample before the clip ends.
    known_active = [(0.0, (sample_count - 1) / SAMPLE_RATE_HZ)]
    stem = _target_stem([_source("t", 0.0, [(-0.5, 2.0)]), _source("z", 90.0, known_active)], sample_count=sample_count)
    assert stem.every_output_frame_nulled_source_ids == ("z",)


def test_unknown_must_null_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="must_null"):
        _target_stem([_source("t", 0.0)])


# --- time-chunked extraction ---------------------------------------------------------------------


def _chunked_stem(tmp_path, trajectories, *, sample_count, base_extractor=None) -> StemExtractionSummary:
    chunking = TimeChunkedExtractionConfig(chunk_seconds=1.0, overlap_seconds=0.1)
    extractor = TimeChunkedMultiSourceExtractor(extraction_config(), tmp_path, config=chunking, base_extractor=base_extractor)
    result = extractor.extract(**_arguments(trajectories, sample_count=sample_count))
    summary = result.report.stems[0]
    assert result.stems[0].every_output_frame_nulled_source_ids == summary.every_output_frame_nulled_source_ids
    return summary


def test_chunked_extraction_intersects_the_every_frame_nulls(tmp_path) -> None:
    duration_s = 3.0
    sources = [_source("t", 0.0, [(0.0, duration_s)]), _source("a", 90.0, [(0.0, 1.4)]), _source("z", -90.0, [(0.0, duration_s)])]
    stem = _chunked_stem(tmp_path, sources, sample_count=int(duration_s * SAMPLE_RATE_HZ))
    assert set(stem.nulled_source_ids) == {"a", "z"}
    assert stem.every_output_frame_nulled_source_ids == ("z",)


def test_chunk_without_output_of_the_target_does_not_fail_the_every_frame_nulls(tmp_path) -> None:
    # The target fades out just before the second chunk's window starts at 0.9 s: that chunk still extracts
    # it (activity guard) and its first frames reach back over the target, but it delivers no target sample.
    duration_s = 3.0
    target_end_s = 0.9 - ACTIVITY_FADE_S - PADDING_REACH_S
    sources = [_source("t", 0.0, [(0.2, target_end_s)]), _source("z", -90.0, [(0.0, 0.899)])]
    stem = _chunked_stem(tmp_path, sources, sample_count=int(duration_s * SAMPLE_RATE_HZ))
    assert any("extracted in 2/3 chunks" in note for note in stem.gain_notes)
    assert stem.every_output_frame_nulled_source_ids == ("z",)


class _ExtractorLosingItsEveryFrameReport:
    """Reports every-frame nulls for the first chunk only, then answers like the Rust sidecar client."""

    def __init__(self) -> None:
        self.call_count = 0

    def extract(self, **arguments) -> ExtractionResult:
        result = LcmvMultiSourceExtractor(extraction_config()).extract(**arguments)
        self.call_count += 1
        if self.call_count == 1:
            return result
        stems = tuple(
            replace(stem, every_output_frame_nulled_source_ids=(), contributing_output_frame_count=None)
            for stem in result.report.stems
        )
        report: ExtractionReport = replace(result.report, stems=stems)
        return replace(result, report=report)


def test_chunk_that_does_not_report_the_field_counts_as_not_nulled(tmp_path) -> None:
    duration_s = 3.0
    sources = [_source("t", 0.0, [(0.0, duration_s)]), _source("z", -90.0, [(0.0, duration_s)])]
    stem = _chunked_stem(
        tmp_path, sources, sample_count=int(duration_s * SAMPLE_RATE_HZ), base_extractor=_ExtractorLosingItsEveryFrameReport()
    )
    assert stem.nulled_source_ids == ("z",)
    assert stem.every_output_frame_nulled_source_ids == ()


def test_rust_sidecar_summary_claims_no_every_frame_null() -> None:
    wire = {
        "source_id": "t",
        "covariance_tier": "spatially_white",
        "target_silent_frame_count": 0,
        "target_active_frame_count": 10,
        "diagonal_loading_trace_relative": 0.0,
        "nulled_source_indices": [1],
        "dropped_nulls": [],
        "zero_energy_bin_count": 0,
        "postfilter_disabled_reason": "floor_zero_decibels",
    }
    summary = stem_summary_from_wire(wire, ("t", "z"), LcmvExtractorTuning())
    assert summary.nulled_source_ids == ("z",)
    assert summary.every_output_frame_nulled_source_ids == ()
