"""WAV rendering for ``GET /api/v1/nodes/{node_id}/audio/recent`` (listen-check audio).

``level=listening`` is for ears: lost packets are concealed on this copy
exactly like the sidecar's listenable windows (``core/listener_gap_concealment``),
so a gap neither clicks nor plays as a hard dropout. ``level=canonical`` serves
the buffer as it is (zero fill visible) for debugging. The buffer itself is
never modified.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from minimappr.audio_processing.levels import apply_level_profile
from minimappr.audio_processing.profiles import LISTENING_PROFILE_NAME, load_audio_processing_configuration
from minimappr.core.ambisonics import wav_multichannel_bytes
from minimappr.core.listener_gap_concealment import conceal_listener_gaps
from minimappr.utils.audio import mono_mix

LISTENING_LEVEL = "listening"


@dataclass(frozen=True, slots=True)
class RecentNodeAudioRender:
    wav_bytes: bytes
    render_mode: str
    selected_channel: str
    source_channel_count: int
    clip_sample_count: int
    concealed_sample_count: int
    level_report: Any | None


def _select_rendered_channels(
    channels_first: np.ndarray, channel: int | None, render: str
) -> tuple[np.ndarray, str, str] | None:
    if channel is not None:
        if channel >= channels_first.shape[0]:
            return None
        return channels_first[channel : channel + 1], "single_channel", str(channel)
    if render == "multichannel":
        return channels_first, "multichannel", "all"
    if render == "mix":
        return mono_mix(channels_first)[None, :], "mix", "mix"
    if channels_first.shape[0] > 2:
        # Blindly summing a compact array's raw channels adds comb filtering to
        # listen-check audio. Default multichannel arrays to ch0 unless the
        # caller explicitly requests a mix or multichannel WAV.
        return channels_first[0:1], "auto_first_channel", "0"
    return mono_mix(channels_first)[None, :], "auto_mix", "mix"


def render_recent_node_audio(
    *,
    channel_windows: list[np.ndarray],
    channel_coverage: list[np.ndarray],
    sample_rate_hz: int,
    channel: int | None,
    render: str,
    level: str,
    audio_processing_config_path: Path | str | None,
) -> RecentNodeAudioRender | None:
    """The WAV for one node's recent channels (in channel-index order); None when
    ``channel`` names a channel the node does not have. CPU-bound: run off the loop."""
    common_samples = min(window.size for window in channel_windows)
    channels_first = np.vstack([window[-common_samples:] for window in channel_windows]).astype(np.float32, copy=False)
    concealed_sample_count = 0
    if level == LISTENING_LEVEL:
        coverage_first = np.vstack([mask[-common_samples:] for mask in channel_coverage])
        channels_first, concealed_sample_count = conceal_listener_gaps(channels_first, coverage_first, sample_rate_hz)
    selection = _select_rendered_channels(channels_first, channel, render)
    if selection is None:
        return None
    rendered, render_mode, selected_channel = selection
    level_report = None
    if level == LISTENING_LEVEL:
        profile = load_audio_processing_configuration(audio_processing_config_path).profile(LISTENING_PROFILE_NAME)
        rendered, level_report = apply_level_profile(rendered, profile)
    return RecentNodeAudioRender(
        wav_bytes=wav_multichannel_bytes(rendered, sample_rate_hz=sample_rate_hz),
        render_mode=render_mode,
        selected_channel=selected_channel,
        source_channel_count=len(channel_windows),
        clip_sample_count=common_samples,
        concealed_sample_count=concealed_sample_count,
        level_report=level_report,
    )
