"""Microphones that recorded only digital silence: a dead one sends exact zeros, a stuck data line one constant value."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# Even a quiet, coarsely quantised microphone changes value far more often than this.
SILENT_CHANNEL_MAXIMUM_CHANGING_FRACTION = 0.01


def silent_channel_indices(channels_first: NDArray) -> list[int]:
    """Channels that hold one value almost throughout; none for an empty recording."""
    sample_count = channels_first.shape[1]
    if sample_count == 0:
        return []
    changing_fraction = np.count_nonzero(channels_first[:, 1:] != channels_first[:, :-1], axis=1) / sample_count
    return np.flatnonzero(changing_fraction <= SILENT_CHANNEL_MAXIMUM_CHANGING_FRACTION).tolist()
