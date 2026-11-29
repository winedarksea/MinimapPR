"""A-to-B Ambisonic bed encoding and removal of beamformed objects from the bed."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from minimappr.core.ambi_atob import atob_foa
from minimappr.core.iamf_object_slot import IamfObjectSlot
from minimappr.recording_render.render_types import SAMPLE_RATE_HZ, TrackTrajectory
from minimappr.spatial_audio import encode_ambisonics
from minimappr.spatial_audio.objects import (
    subtract_object_slot_from_bed,
    subtract_objects_from_bed,
)


def _encode_ambisonic_bed(
    raw_channels: NDArray[np.float32],
    capture_rate_hz: int,
    iamf_ambi_profile: str,
) -> NDArray[np.float32]:
    if iamf_ambi_profile == "linear_v1":
        return atob_foa(raw_channels, capture_rate_hz)
    return encode_ambisonics(
        raw_channels,
        capture_rate_hz,
        profile=iamf_ambi_profile,
    )


def _subtract_object_slot(
    bed_full: NDArray[np.float32],
    slot: IamfObjectSlot | None,
    samples_per_unit: int,
    n_samples: int,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> NDArray[np.float32]:
    """Remove only the selected IAMF object slot from the Ambisonic bed."""
    return subtract_object_slot_from_bed(
        bed_full,
        slot,
        samples_per_unit,
        n_samples,
        sample_rate_hz=sample_rate_hz,
    )


def _subtract_objects(
    bed_full: NDArray[np.float32],
    object_tracks: dict[str, NDArray[np.float32]],
    trajectories: list[TrackTrajectory],
    n_samples: int,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> NDArray[np.float32]:
    """B_clean(t) = B_full(t) − Σᵢ Y_obj_i(t) · O_i(t).

    Processes in SUBTRACT_BLOCK-sized blocks.  Within each block the steering
    direction is interpolated from the track's waypoints, so the subtraction
    tracks the actual acoustic trajectory rather than a static mean position.
    """
    return subtract_objects_from_bed(
        bed_full,
        object_tracks,
        trajectories,
        n_samples,
        sample_rate_hz=sample_rate_hz,
    )
