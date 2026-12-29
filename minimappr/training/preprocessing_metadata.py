"""The ``preprocessing`` block of an embedding head's metadata."""

from __future__ import annotations

from typing import Any

from minimappr.audio_processing.profiles import AudioProcessingProfile, profile_fingerprint
from minimappr.classifiers.yamnet import YAMNET_PREPROCESS_VERSION


def preprocessing_metadata(profile: AudioProcessingProfile) -> dict[str, Any]:
    """Describe the profile the training embeddings were really computed with."""
    gain_stage = next(stage for stage in profile.stages if stage.get("type") == "bounded_rms_gain")
    return {
        "version": YAMNET_PREPROCESS_VERSION,
        "profile": profile.name,
        "fingerprint": profile_fingerprint(profile),
        # Rounded to drop the dB round-trip noise.
        "target_rms": round(10.0 ** (float(gain_stage["target_rms_dbfs"]) / 20.0), 6),
        "max_input_gain": round(10.0 ** (float(gain_stage["max_gain_db"]) / 20.0), 6),
    }
