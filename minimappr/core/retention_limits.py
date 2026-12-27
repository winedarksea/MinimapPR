"""The longest time any stored data may be kept.

Expiry times are nanoseconds in SQLite's 64-bit integers. A retention of a few hundred
years no longer fits: every cleanup cycle would fail, and so would storing a detection.
"""

from __future__ import annotations

import logging
import math
from dataclasses import fields
from typing import Any

logger = logging.getLogger(__name__)

SECONDS_PER_DAY = 86_400
# A hundred years. The settings page has the same limit (``LONGEST_RETENTION_DAYS``).
LONGEST_RETENTION_DAYS = 36_500
LONGEST_RETENTION_SECONDS = LONGEST_RETENTION_DAYS * SECONDS_PER_DAY


def longest_retention(key: str) -> int | None:
    """The upper limit of a setting in its own unit; ``None`` if it is no retention time."""
    if "retention" not in key:
        return None
    if key.endswith("_seconds"):
        return LONGEST_RETENTION_SECONDS
    return LONGEST_RETENTION_DAYS if key.endswith("_days") else None


def retention_limit_error(key: str, value: object) -> str | None:
    limit = longest_retention(key)
    if limit is None or value <= limit:  # type: ignore[operator]
        return None
    return too_long_retention_message(key, limit)


def too_long_retention_message(name: str, limit: int) -> str:
    return f"{name}: must be at most {limit} ({LONGEST_RETENTION_DAYS} days, about 100 years)"


def shorten_too_long_retention(settings: Any) -> None:
    """For values stored before there was a limit: they must stop neither the server nor the cleanup.

    A value that is no number at all is refused.
    """
    for field in fields(settings):
        limit = longest_retention(field.name)
        if limit is None:
            continue
        # NaN passes every "too small" and "too long" check and fails only in the cleanup.
        if math.isnan(getattr(settings, field.name)):
            raise ValueError(f"{field.name} must be a number")
        if getattr(settings, field.name) > limit:
            logger.warning(
                "%s=%s is longer than can be stored; using %s", field.name, getattr(settings, field.name), limit
            )
            setattr(settings, field.name, limit)


def long_tier_retention_seconds(*, long_seconds: int, detection_metadata_seconds: int) -> int:
    """How long long-tier rows stay: never shorter than ordinary ones. Negative = always.

    Only the metadata time can be changed on the settings page; on its own it would
    otherwise pass the long tier and keep the server from starting.
    """
    return long_seconds if long_seconds < 0 else max(long_seconds, detection_metadata_seconds)


def long_tier_retention_seconds_in_force(settings: Any) -> int:
    return long_tier_retention_seconds(
        long_seconds=settings.retention_long_seconds,
        detection_metadata_seconds=settings.retention_detection_metadata_seconds,
    )
