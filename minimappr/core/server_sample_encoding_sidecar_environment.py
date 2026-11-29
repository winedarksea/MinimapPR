"""Sidecar launch environment for the server-side sample encodings (plan 4E).

``classifier_render_f32le_enabled``: classifier render, helper request and
``raw_render_bytes`` go f32le instead of 16-bit. ``raw_audio_frame_pcm24le_enabled``:
``raw_audio_frame`` manifests carry packed pcm24le. Both are read by the
sidecar at spawn (restart-required) and default off; Python ingest decodes
whatever ``sample_format`` a manifest states, so it needs no flag.
"""

from __future__ import annotations

from typing import Any

CLASSIFIER_RENDER_F32LE_ENABLED_ENV = "MINIMAPPR_CLASSIFIER_RENDER_F32LE_ENABLED"
RAW_AUDIO_FRAME_PCM24LE_ENABLED_ENV = "MINIMAPPR_RAW_AUDIO_FRAME_PCM24LE_ENABLED"


def server_sample_encoding_sidecar_environment(settings: Any) -> dict[str, str]:
    return {
        CLASSIFIER_RENDER_F32LE_ENABLED_ENV: str(
            bool(getattr(settings, "classifier_render_f32le_enabled", False))
        ).lower(),
        RAW_AUDIO_FRAME_PCM24LE_ENABLED_ENV: str(
            bool(getattr(settings, "raw_audio_frame_pcm24le_enabled", False))
        ).lower(),
    }
