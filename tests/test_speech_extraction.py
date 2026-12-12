"""S3 extraction seam: reference-microphone extractor, buffer fetcher, method registry."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.core.speech_contracts import SpeechExtractionMethod
from minimappr.core.speech_extraction import (
    CachingSpeechExtractorResolver,
    PinnedBufferClipAudioFetcher,
    ReferenceMicrophoneChannelSelection,
    ReferenceMicrophoneExtractorConfig,
    ReferenceMicrophoneSpeechExtractor,
    SpeechClipAudioUnavailableError,
    SpeechExtractionMethodUnavailableError,
    SpeechExtractorBuildContext,
    build_speech_extractor,
    registered_speech_extraction_methods,
)
from tests.speech_pipeline_test_helpers import (
    SAMPLE_RATE_HZ,
    StubPinnedBuffer,
    make_node_only_attribution,
    make_utterance,
)


async def test_highest_rms_channel_selects_loudest_capsule_over_clip_window() -> None:
    buffer = StubPinnedBuffer({"node-a:ch0": 0.05, "node-a:ch1": 0.4})
    extractor = ReferenceMicrophoneSpeechExtractor(audio_fetcher=PinnedBufferClipAudioFetcher(buffer))
    utterance = make_utterance()

    audio = await extractor.extract(utterance, make_node_only_attribution())

    assert buffer.extract_calls == [(utterance.sensor_ids, utterance.clip_start_ns, utterance.clip_end_ns)]
    assert audio.method is SpeechExtractionMethod.CLEAREST_CHANNEL
    assert audio.samples.dtype == np.float32
    assert audio.sample_rate_hz == SAMPLE_RATE_HZ and audio.start_ns == utterance.clip_start_ns
    assert np.max(np.abs(audio.samples)) == pytest.approx(0.4, abs=1e-3)
    assert "sensor=node-a:ch1" in audio.notes[0]


async def test_channel_mean_selection() -> None:
    buffer = StubPinnedBuffer({"node-a:ch0": 0.1, "node-a:ch1": 0.3})
    extractor = ReferenceMicrophoneSpeechExtractor(
        audio_fetcher=PinnedBufferClipAudioFetcher(buffer),
        config=ReferenceMicrophoneExtractorConfig(channel_selection=ReferenceMicrophoneChannelSelection.CHANNEL_MEAN),
    )
    audio = await extractor.extract(make_utterance(), make_node_only_attribution())
    assert np.max(np.abs(audio.samples)) == pytest.approx(0.2, abs=1e-3)
    assert audio.notes[0].startswith("reference_microphone:channel_mean")


async def test_empty_buffer_window_raises_explicit_error() -> None:
    class _EmptyBuffer:
        async def extract_range_with_coverage(self, sensor_ids, start_ns, end_ns):
            raise RuntimeError("no audio data found in Python buffer for time range")

    fetcher = PinnedBufferClipAudioFetcher(_EmptyBuffer())
    with pytest.raises(SpeechClipAudioUnavailableError):
        await fetcher.fetch(make_utterance())
    with pytest.raises(SpeechClipAudioUnavailableError):
        await fetcher.fetch(make_utterance(sensor_ids=()))


def test_registry_builds_reference_extractor_and_refuses_unimplemented_beams() -> None:
    context = SpeechExtractorBuildContext(audio_fetcher=PinnedBufferClipAudioFetcher(StubPinnedBuffer()))
    assert SpeechExtractionMethod.CLEAREST_CHANNEL in registered_speech_extraction_methods()
    assert isinstance(build_speech_extractor("clearest_channel", context), ReferenceMicrophoneSpeechExtractor)
    if SpeechExtractionMethod.LCMV_BEAM not in registered_speech_extraction_methods():
        with pytest.raises(SpeechExtractionMethodUnavailableError, match="lcmv_beam"):
            build_speech_extractor("lcmv_beam", context)
    with pytest.raises(SpeechExtractionMethodUnavailableError, match="unknown"):
        build_speech_extractor("neural", context)


def test_resolver_caches_one_extractor_per_method() -> None:
    resolver = CachingSpeechExtractorResolver(
        SpeechExtractorBuildContext(audio_fetcher=PinnedBufferClipAudioFetcher(StubPinnedBuffer()))
    )
    assert resolver.resolve("clearest_channel") is resolver.resolve(" Clearest_Channel ")
