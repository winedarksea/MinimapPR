"""Speech extraction seam (C3 ``SpeechExtractor``): utterance clip -> one mono signal.

The registry is keyed by the ``speech_extraction_method`` Settings value. This
module ships the reference-microphone extractor registered under
``clearest_channel``; S5 registers ``delay_and_sum_beam`` / ``lcmv_beam`` via
:func:`register_speech_extractor`. An unregistered method raises
:class:`SpeechExtractionMethodUnavailableError` rather than degrading to another
method, so the method stored on every transcript row is the one that ran.

Clip audio comes from the live ``MultiSensorBuffer`` window the scanner pinned at
onset (``extract_range_with_coverage`` snapshots under a short lock and slices
outside it, so the ingest path is not blocked). A clip is listening audio (it
goes to speech-to-text and playback), so lost packets are concealed on the clip
copy like the sidecar's listenable windows (``core/listener_gap_concealment``).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable, Protocol

import numpy as np
from numpy.typing import NDArray

from minimappr.core.listener_gap_concealment import conceal_listener_gaps
from minimappr.core.speech_contracts import (
    ExtractedSpeechAudio,
    SpeechExtractionMethod,
    SpeechExtractor,
    SpeechUtterance,
    TrackAttribution,
)


class SpeechExtractionMethodUnavailableError(RuntimeError):
    """The configured extraction method has no registered implementation."""


class SpeechClipAudioUnavailableError(RuntimeError):
    """The pinned buffer window held no audio for the utterance's sensors."""


@dataclass(frozen=True, slots=True, eq=False)
class SpeechClipAudio:
    """Multichannel clip in ``utterance.sensor_ids`` order (rows = sensors)."""

    channels: NDArray[np.float32]
    sample_rate_hz: int
    start_ns: int
    sensor_ids: tuple[str, ...]
    # Samples across all channels that were lost packets, concealed for listening.
    concealed_sample_count: int = 0


class SpeechClipAudioFetcher(Protocol):
    async def fetch(self, utterance: SpeechUtterance) -> SpeechClipAudio: ...


class PinnedBufferClipAudioFetcher:
    """Reads ``[clip_start_ns, clip_end_ns)`` for the utterance's sensors from the
    live buffer (the pin taken at onset keeps that window from being evicted)."""

    def __init__(self, buffer: Any) -> None:
        self._buffer = buffer

    async def fetch(self, utterance: SpeechUtterance) -> SpeechClipAudio:
        if not utterance.sensor_ids:
            raise SpeechClipAudioUnavailableError(f"utterance {utterance.utterance_id} names no sensors")
        try:
            channels, sample_rate_hz, _sync_diagnostics, coverage = await self._buffer.extract_range_with_coverage(
                list(utterance.sensor_ids), utterance.clip_start_ns, utterance.clip_end_ns
            )
        except RuntimeError as exc:  # the read raises RuntimeError when the window is empty
            raise SpeechClipAudioUnavailableError(f"utterance {utterance.utterance_id}: {exc}") from exc
        channels = np.atleast_2d(np.asarray(channels, dtype=np.float32))
        if channels.shape[1] == 0:
            raise SpeechClipAudioUnavailableError(f"utterance {utterance.utterance_id}: empty clip window")
        # Concealment works on a copy: the buffer stays zero-filled for localization and classifiers.
        listening_channels, concealed_sample_count = await asyncio.to_thread(
            conceal_listener_gaps, channels, np.atleast_2d(coverage), int(sample_rate_hz)
        )
        return SpeechClipAudio(
            channels=listening_channels,
            sample_rate_hz=int(sample_rate_hz),
            start_ns=utterance.clip_start_ns,
            sensor_ids=tuple(utterance.sensor_ids),
            concealed_sample_count=concealed_sample_count,
        )


class ReferenceMicrophoneChannelSelection(StrEnum):
    # Highest-RMS capsule: on a 5 cm tetra the capsule facing the talker wins a
    # few dB of direct-to-reverberant ratio, with no steering needed.
    HIGHEST_RMS_CHANNEL = "highest_rms_channel"
    # Plain channel mean: coherent for broadside sound, slightly lowers
    # uncorrelated capsule noise; no direction assumed.
    CHANNEL_MEAN = "channel_mean"


@dataclass(frozen=True, slots=True)
class ReferenceMicrophoneExtractorConfig:
    """``channel_selection``: how the reference signal is formed from the capsules."""

    channel_selection: ReferenceMicrophoneChannelSelection = ReferenceMicrophoneChannelSelection.HIGHEST_RMS_CHANNEL


def _rms_dbfs(samples: NDArray[np.float32]) -> float:
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if samples.size else 0.0
    return 20.0 * np.log10(rms) if rms > 0.0 else float("-inf")


class ReferenceMicrophoneSpeechExtractor:
    """No-steering extractor: one capsule (or the capsule mean) of the node.
    Needs no track or bearing, so it works for every attribution tier."""

    method = SpeechExtractionMethod.CLEAREST_CHANNEL

    def __init__(
        self,
        *,
        audio_fetcher: SpeechClipAudioFetcher,
        config: ReferenceMicrophoneExtractorConfig = ReferenceMicrophoneExtractorConfig(),
    ) -> None:
        self._audio_fetcher = audio_fetcher
        self._config = config

    async def extract(self, utterance: SpeechUtterance, attribution: TrackAttribution) -> ExtractedSpeechAudio:
        clip = await self._audio_fetcher.fetch(utterance)
        samples, note = self._select_reference_signal(clip)
        return ExtractedSpeechAudio(
            samples=np.ascontiguousarray(samples, dtype=np.float32),
            sample_rate_hz=clip.sample_rate_hz,
            start_ns=clip.start_ns,
            method=self.method,
            notes=(note,),
        )

    def _select_reference_signal(self, clip: SpeechClipAudio) -> tuple[NDArray[np.float32], str]:
        selection = self._config.channel_selection
        if selection is ReferenceMicrophoneChannelSelection.CHANNEL_MEAN:
            return clip.channels.mean(axis=0), f"reference_microphone:{selection.value} channels={len(clip.sensor_ids)}"
        channel_energies = np.sum(np.square(clip.channels, dtype=np.float64), axis=1)
        chosen_index = int(np.argmax(channel_energies))
        chosen = clip.channels[chosen_index]
        return chosen, (
            f"reference_microphone:{selection.value} sensor={clip.sensor_ids[chosen_index]} "
            f"rms_dbfs={_rms_dbfs(chosen):.1f}"
        )


@dataclass(frozen=True, slots=True)
class SpeechExtractorBuildContext:
    """What an extractor builder receives (S5 extends it with array geometry)."""

    audio_fetcher: SpeechClipAudioFetcher
    reference_microphone: ReferenceMicrophoneExtractorConfig = ReferenceMicrophoneExtractorConfig()


SpeechExtractorBuilder = Callable[[SpeechExtractorBuildContext], SpeechExtractor]

_SPEECH_EXTRACTOR_BUILDERS: dict[SpeechExtractionMethod, SpeechExtractorBuilder] = {
    SpeechExtractionMethod.CLEAREST_CHANNEL: lambda context: ReferenceMicrophoneSpeechExtractor(
        audio_fetcher=context.audio_fetcher, config=context.reference_microphone
    ),
}


def register_speech_extractor(method: SpeechExtractionMethod, builder: SpeechExtractorBuilder) -> None:
    """S5 entry point for the beam extractors."""
    _SPEECH_EXTRACTOR_BUILDERS[SpeechExtractionMethod(method)] = builder


def registered_speech_extraction_methods() -> frozenset[SpeechExtractionMethod]:
    return frozenset(_SPEECH_EXTRACTOR_BUILDERS)


def build_speech_extractor(method_name: str, context: SpeechExtractorBuildContext) -> SpeechExtractor:
    try:
        method = SpeechExtractionMethod(str(method_name).strip().lower())
    except ValueError as exc:
        raise SpeechExtractionMethodUnavailableError(f"unknown speech_extraction_method {method_name!r}") from exc
    builder = _SPEECH_EXTRACTOR_BUILDERS.get(method)
    if builder is None:
        registered = sorted(item.value for item in _SPEECH_EXTRACTOR_BUILDERS)
        raise SpeechExtractionMethodUnavailableError(
            f"speech_extraction_method {method.value!r} has no implementation yet (registered: {registered})"
        )
    return builder(context)


class CachingSpeechExtractorResolver:
    """Returns the extractor for the *current* ``speech_extraction_method`` (the
    key is PATCH-able), building each method once."""

    def __init__(self, context: SpeechExtractorBuildContext) -> None:
        self._context = context
        self._extractors_by_method_name: dict[str, SpeechExtractor] = {}

    def resolve(self, method_name: str) -> SpeechExtractor:
        key = str(method_name).strip().lower()
        extractor = self._extractors_by_method_name.get(key)
        if extractor is None:
            extractor = build_speech_extractor(key, self._context)
            self._extractors_by_method_name[key] = extractor
        return extractor
