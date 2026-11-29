"""A-to-B Ambisonic bed encoding for the ambisonics-only render (no objects).

The object render does not subtract objects from a bed: it A-to-B's the
microphone-domain residual (``single_node_object_render``).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from minimappr.core.ambi_atob import atob_foa
from minimappr.spatial_audio import encode_ambisonics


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
