"""Limits of the review queue."""

from __future__ import annotations

RECENT_DAYS = 7
# Nodes keep their own time (GPS or NTP); a call they stamp a little ahead of the server is listed at once.
DEFAULT_REVIEW_QUEUE_CLOCK_TOLERANCE_SECONDS = 120.0
