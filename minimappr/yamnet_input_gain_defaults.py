"""Default level conditioning ahead of YAMNet, shared by config, profiles and the classifier.

Imports nothing from ``minimappr``, so ``config`` can use it without a cycle.
The values equal the tracked ``data/audio_processing.json``: the shipped drone
head was trained with them and checks a hash of their exact text.
"""

from __future__ import annotations

import math

YAMNET_DEFAULT_TARGET_RMS = 0.10
YAMNET_DEFAULT_MAX_INPUT_GAIN = 32.0
YAMNET_DEFAULT_PEAK_CEILING = 0.98
# 32x in dB as the tracked profile and the Rust chain write it;
# 20*log10(32) differs in the last digit, which changes the fingerprint.
_YAMNET_DEFAULT_MAX_GAIN_DB = 30.10299956639812


def yamnet_max_gain_db(max_input_gain: float) -> float:
    if max_input_gain == YAMNET_DEFAULT_MAX_INPUT_GAIN:
        return _YAMNET_DEFAULT_MAX_GAIN_DB
    return 20.0 * math.log10(max_input_gain)
