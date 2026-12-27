"""Makes run-time counters safe to send as JSON."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def plain_json_value(value: Any) -> Any:
    """Text keys, Python numbers, and None for a float that is not finite.

    Status blocks are filled by many parts of the pipeline. One numpy counter, tuple key
    or ``inf`` among them would otherwise turn the whole status into a 500.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): plain_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_json_value(item) for item in value]
    return value
