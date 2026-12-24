"""S5 beam extractors: distortionless DAS, LCMV nulls the other track, explicit
errors without a direction, registration into S3's registry."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core import speech_extraction
from minimappr.core.speech_beam_extractors import (
    DelayAndSumBeamSpeechExtractor,
    LcmvBeamSpeechExtractor,
    SpeechBeamExtractorDependencies,
    SpeechExtractionDirectionUnavailableError,
    SpeechExtractionScene,
    register_speech_beam_extractors,
)
from minimappr.core.speech_contracts import AttributionTier, SpeechExtractionMethod, TrackAttribution
from minimappr.core.speech_extraction import (
    CachingSpeechExtractorResolver,
    PinnedBufferClipAudioFetcher,
    SpeechExtractorBuildContext,
    build_speech_extractor,
)
from minimappr.core.speech_node_array_geometry import RegistrySpeechNodeArrayGeometryProvider
from minimappr.object_render.types import ActivityInterval
from tests.speech_attribution_test_helpers import (
    NODE_ID,
    NODE_POSITION_M,
    NS_PER_SECOND,
    SENSOR_IDS,
    ScriptedSceneBuffer,
    StubNodeRegistry,
    propagate_point_source,
)
from tests.speech_pipeline_test_helpers import make_utterance

SAMPLE_RATE_HZ = 48_000
TARGET_POSITION_M = (3.0, 0.0, 1.5)
INTERFERER_POSITION_M = (0.0, 3.0, 1.5)
ROLL_S = 0.3
VOICED_S = 1.0


def _band_limited_noise(seed: int, sample_count: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.standard_normal(sample_count))
    frequencies = np.fft.rfftfreq(sample_count, d=1.0 / SAMPLE_RATE_HZ)
    spectrum[(frequencies < 300.0) | (frequencies > 6000.0)] = 0.0
    return np.fft.irfft(spectrum, n=sample_count)


def _microphones() -> np.ndarray:
    return np.stack([descriptor.position_m for descriptor in StubNodeRegistry().descriptors])


def _scene_signals():
    """Target voiced only in the voiced span (silent in the rolls), interferer throughout."""
    sample_count = int((VOICED_S + 2 * ROLL_S) * SAMPLE_RATE_HZ)
    voiced = slice(int(ROLL_S * SAMPLE_RATE_HZ), int((ROLL_S + VOICED_S) * SAMPLE_RATE_HZ))
    target = np.zeros(sample_count)
    target[voiced] = _band_limited_noise(1, voiced.stop - voiced.start)
    interferer = _band_limited_noise(2, sample_count)
    microphones = _microphones()
    centroid = NODE_POSITION_M[None, :]
    return {
        "mix": propagate_point_source(target, SAMPLE_RATE_HZ, TARGET_POSITION_M, microphones)
        + propagate_point_source(interferer, SAMPLE_RATE_HZ, INTERFERER_POSITION_M, microphones),
        "target_only": propagate_point_source(target, SAMPLE_RATE_HZ, TARGET_POSITION_M, microphones),
        "target_ref": propagate_point_source(target, SAMPLE_RATE_HZ, TARGET_POSITION_M, centroid)[0],
        "interferer_ref": propagate_point_source(interferer, SAMPLE_RATE_HZ, INTERFERER_POSITION_M, centroid)[0],
        "voiced": voiced,
    }


def _utterance():
    return make_utterance(
        node_id=NODE_ID,
        sensor_ids=SENSOR_IDS,
        start_ns=10 * NS_PER_SECOND,
        duration_ns=int(VOICED_S * NS_PER_SECOND),
        roll_ns=int(ROLL_S * NS_PER_SECOND),
    )


def _attribution(track_id, position_m, tier=AttributionTier.TRACK_POSITION, **kwargs):
    return TrackAttribution(tier=tier, track_id=track_id, zone_ids=(), position_m=position_m, **kwargs)


def _dependencies():
    return SpeechBeamExtractorDependencies(
        node_geometry_provider=RegistrySpeechNodeArrayGeometryProvider(registry=StubNodeRegistry()),
        object_recording_config_provider=Settings().object_recording_config,
    )


def _extractor(cls, channels):
    buffer = ScriptedSceneBuffer(channels, SAMPLE_RATE_HZ)
    return cls(audio_fetcher=PinnedBufferClipAudioFetcher(buffer), dependencies=_dependencies()), buffer


def _sir_db(output, signals) -> float:
    voiced = signals["voiced"]
    basis = np.stack([signals["target_ref"][voiced], signals["interferer_ref"][voiced]], axis=1)
    (target_gain, interferer_gain), *_ = np.linalg.lstsq(basis, output[voiced], rcond=None)
    target_power = target_gain**2 * np.mean(basis[:, 0] ** 2)
    interferer_power = interferer_gain**2 * np.mean(basis[:, 1] ** 2)
    return float(10.0 * np.log10(target_power / interferer_power))


async def test_delay_and_sum_is_distortionless_towards_the_track():
    signals = _scene_signals()
    extractor, _ = _extractor(DelayAndSumBeamSpeechExtractor, signals["target_only"])
    extracted = await extractor.extract(_utterance(), _attribution("trk-t", TARGET_POSITION_M))
    assert extracted.method is SpeechExtractionMethod.DELAY_AND_SUM_BEAM
    voiced = signals["voiced"]
    reference = signals["target_ref"][voiced]
    error = extracted.samples[voiced] - reference
    assert 10 * np.log10(np.sum(error**2) / np.sum(reference**2)) < -30.0
    assert "distance_observed=True" in extracted.notes[0]


async def test_delay_and_sum_steers_along_a_node_bearing_at_nominal_distance():
    signals = _scene_signals()
    extractor, _ = _extractor(DelayAndSumBeamSpeechExtractor, signals["target_only"])
    bearing = _attribution(
        "trk-b", tuple(NODE_POSITION_M), tier=AttributionTier.NODE_BEARING, bearing_azimuth_deg=0.0, bearing_elevation_deg=0.0
    )
    extracted = await extractor.extract(_utterance(), bearing)
    assert "node_bearing" in extracted.notes[0] and "distance_observed=False" in extracted.notes[0]
    voiced = signals["voiced"]
    correlation = np.corrcoef(extracted.samples[voiced], signals["target_ref"][voiced])[0, 1]
    assert correlation > 0.99


async def test_lcmv_nulls_the_other_track_far_beyond_delay_and_sum():
    signals = _scene_signals()
    target = _attribution("trk-t", TARGET_POSITION_M)
    interferer = _attribution("trk-i", INTERFERER_POSITION_M)
    clip_span = (ActivityInterval(int(9.7 * NS_PER_SECOND), int(11.3 * NS_PER_SECOND)),)
    scene = SpeechExtractionScene(target=target, interferers=(interferer,), activity_intervals_by_track_id={"trk-i": clip_span})
    lcmv, _ = _extractor(LcmvBeamSpeechExtractor, signals["mix"])
    das, _ = _extractor(DelayAndSumBeamSpeechExtractor, signals["mix"])
    lcmv_out = await lcmv.extract_in_scene(_utterance(), scene)
    das_out = await das.extract_in_scene(_utterance(), scene)
    lcmv_sir, das_sir = _sir_db(lcmv_out.samples, signals), _sir_db(das_out.samples, signals)
    assert lcmv_out.method is SpeechExtractionMethod.LCMV_BEAM
    assert "nulled=trk-i" in lcmv_out.notes[0]
    assert lcmv_out.nulled_track_ids == ("trk-i",) and das_out.nulled_track_ids == ()
    assert lcmv_sir >= 20.0, (lcmv_sir, das_sir)
    assert lcmv_sir - das_sir >= 15.0, (lcmv_sir, das_sir)


async def test_lcmv_reports_interferer_without_direction():
    signals = _scene_signals()
    lcmv, _ = _extractor(LcmvBeamSpeechExtractor, signals["mix"])
    blind = _attribution("trk-blind", None, tier=AttributionTier.NODE_ONLY)
    extracted = await lcmv.extract_in_scene(
        _utterance(), SpeechExtractionScene(target=_attribution("trk-t", TARGET_POSITION_M), interferers=(blind,))
    )
    assert "interferer_without_direction:trk-blind" in extracted.notes
    assert extracted.nulled_track_ids == ()  # the pipeline drops the row if trk-blind was policy-skipped


async def test_lcmv_nulls_a_must_null_interferer_without_known_activity():
    # A policy-skipped talker is nulled over the whole clip even with no
    # activity intervals for it (privacy: tracked activity can have gaps).
    signals = _scene_signals()
    lcmv, _ = _extractor(LcmvBeamSpeechExtractor, signals["mix"])
    scene = SpeechExtractionScene(
        target=_attribution("trk-t", TARGET_POSITION_M),
        interferers=(_attribution("trk-i", INTERFERER_POSITION_M),),
        must_null_track_ids=frozenset({"trk-i"}),
    )
    extracted = await lcmv.extract_in_scene(_utterance(), scene)
    assert extracted.nulled_track_ids == ("trk-i",)
    assert _sir_db(extracted.samples, signals) >= 20.0


def _whole_clip_scene(target_id, others, **scene_arguments):
    """``others``: track id -> position; the regular ones are active exactly while the target is voiced."""
    voiced = (ActivityInterval(10 * NS_PER_SECOND, int((10 + VOICED_S) * NS_PER_SECOND)),)
    return SpeechExtractionScene(
        target=_attribution(target_id, TARGET_POSITION_M),
        interferers=tuple(_attribution(track_id, position) for track_id, position in others.items()),
        activity_intervals_by_track_id={track_id: voiced for track_id in others},
        **scene_arguments,
    )


# Not all at the array's height: the tetra cannot keep one of four same-height talkers and null three.
OTHER_TALKER_POSITIONS_M = {
    "trk-a": (-3.0, 0.5, 3.0),
    "trk-b": (0.5, -3.0, 0.5),
    "trk-c": (0.0, 0.5, 5.0),
}


async def test_must_null_talker_ranked_last_of_four_is_nulled_before_the_other_talkers():
    # All four overlap the target equally, so by rank alone trk-z loses the third null to trk-c
    # and is nulled only in the fade frames around the voiced span.
    signals = _scene_signals()
    lcmv, _ = _extractor(LcmvBeamSpeechExtractor, signals["mix"])
    others = {**OTHER_TALKER_POSITIONS_M, "trk-z": INTERFERER_POSITION_M}
    extracted = await lcmv.extract_in_scene(
        _utterance(), _whole_clip_scene("trk-t", others, must_null_track_ids=frozenset({"trk-z"}))
    )
    assert "trk-z" in extracted.nulled_track_ids
    assert "trk-c:null_budget_exceeded" in extracted.notes[0]
    assert _sir_db(extracted.samples, signals) >= 20.0


async def test_talker_nulled_only_in_the_fade_frames_is_not_listed_as_nulled():
    signals = _scene_signals()
    lcmv, _ = _extractor(LcmvBeamSpeechExtractor, signals["mix"])
    others = {**OTHER_TALKER_POSITIONS_M, "trk-z": INTERFERER_POSITION_M}
    scene = _whole_clip_scene("trk-t", others)
    whole_clip = (ActivityInterval(int(9.7 * NS_PER_SECOND), int(11.3 * NS_PER_SECOND)),)
    scene.activity_intervals_by_track_id["trk-z"] = whole_clip
    extracted = await lcmv.extract_in_scene(_utterance(), scene)
    assert "nulled=trk-a,trk-b,trk-c,trk-z " in extracted.notes[0]
    assert "trk-z" not in extracted.nulled_track_ids


async def test_more_must_null_talkers_than_nulls_leaves_one_unlisted():
    lcmv, _ = _extractor(LcmvBeamSpeechExtractor, _scene_signals()["mix"])
    others = {**OTHER_TALKER_POSITIONS_M, "trk-z": INTERFERER_POSITION_M}
    extracted = await lcmv.extract_in_scene(
        _utterance(), _whole_clip_scene("trk-t", others, must_null_track_ids=frozenset(others))
    )
    assert not frozenset(others).issubset(extracted.nulled_track_ids)
    assert len(extracted.nulled_track_ids) == 3


async def test_must_null_talker_too_close_to_the_target_is_not_listed():
    lcmv, _ = _extractor(LcmvBeamSpeechExtractor, _scene_signals()["mix"])
    others = {"trk-z": (3.0, 0.1, 1.5)}  # 1.9 deg from the target
    extracted = await lcmv.extract_in_scene(
        _utterance(), _whole_clip_scene("trk-t", others, must_null_track_ids=frozenset(others))
    )
    assert extracted.nulled_track_ids == ()
    assert "trk-z:too_close_to_target" in extracted.notes[0]


@pytest.mark.parametrize("sample_count_offset", [-1, 0, 1, 2])
async def test_speech_reaching_both_clip_edges_is_not_dropped_because_of_padding_frames(sample_count_offset):
    # No rolls, and clip lengths around a frame boundary: the first and last STFT frames are
    # mostly zero padding, and the clip can hold a sample more than its nanosecond span.
    sample_count = int(VOICED_S * SAMPLE_RATE_HZ) // 256 * 256 + sample_count_offset
    channels = np.random.default_rng(3).standard_normal((4, sample_count)) * 0.01
    lcmv, _ = _extractor(LcmvBeamSpeechExtractor, channels)
    utterance = make_utterance(
        node_id=NODE_ID, sensor_ids=SENSOR_IDS, start_ns=10 * NS_PER_SECOND,
        duration_ns=(sample_count - 1) * NS_PER_SECOND // SAMPLE_RATE_HZ, roll_ns=0,
    )
    scene = SpeechExtractionScene(
        target=_attribution("trk-t", TARGET_POSITION_M),
        interferers=(_attribution("trk-z", INTERFERER_POSITION_M),),
        must_null_track_ids=frozenset({"trk-z"}),
    )
    extracted = await lcmv.extract_in_scene(utterance, scene)
    assert extracted.nulled_track_ids == ("trk-z",)


@pytest.mark.parametrize("extractor_class", [DelayAndSumBeamSpeechExtractor, LcmvBeamSpeechExtractor])
async def test_attribution_without_direction_raises_before_reading_audio(extractor_class):
    extractor, buffer = _extractor(extractor_class, _scene_signals()["mix"])
    node_only = _attribution(None, tuple(NODE_POSITION_M), tier=AttributionTier.NODE_ONLY)
    with pytest.raises(SpeechExtractionDirectionUnavailableError, match="node_only"):
        await extractor.extract(_utterance(), node_only)
    assert buffer.extract_calls == 0


def test_registration_adds_both_methods_to_the_s3_registry(monkeypatch):
    monkeypatch.setattr(speech_extraction, "_SPEECH_EXTRACTOR_BUILDERS", dict(speech_extraction._SPEECH_EXTRACTOR_BUILDERS))
    register_speech_beam_extractors(_dependencies())
    context = SpeechExtractorBuildContext(audio_fetcher=PinnedBufferClipAudioFetcher(ScriptedSceneBuffer(np.zeros((4, 8)), SAMPLE_RATE_HZ)))
    assert isinstance(build_speech_extractor("delay_and_sum_beam", context), DelayAndSumBeamSpeechExtractor)
    resolver = CachingSpeechExtractorResolver(context)
    assert isinstance(resolver.resolve("lcmv_beam"), LcmvBeamSpeechExtractor)
    assert resolver.resolve("lcmv_beam") is resolver.resolve("LCMV_BEAM")
