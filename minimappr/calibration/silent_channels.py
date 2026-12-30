"""Microphones that recorded only digital silence: a dead or unconnected one sends exact zeros."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# Even a quiet, coarsely quantised microphone is non-zero far more often than this.
SILENT_CHANNEL_MAXIMUM_NONZERO_FRACTION = 0.01


def silent_channel_indices(channels_first: NDArray) -> list[int]:
    """Channels that are zero almost throughout; none for an empty recording."""
    if channels_first.shape[1] == 0:
        return []
    nonzero_fraction = np.count_nonzero(channels_first, axis=1) / channels_first.shape[1]
    return np.flatnonzero(nonzero_fraction <= SILENT_CHANNEL_MAXIMUM_NONZERO_FRACTION).tolist()
