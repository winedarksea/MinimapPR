"""The ``window`` query parameter shared by the analytics routes."""

from __future__ import annotations

from fastapi import HTTPException


def parse_window_ns(window: str) -> int:
    """Parse a compact window string (e.g. '24h', '7d', '30m', '1y') into nanoseconds."""
    if not window:
        raise HTTPException(status_code=400, detail="Empty window")
    unit = window[-1].lower()
    if unit.isdigit():
        # Bare seconds
        try:
            return int(window) * 1_000_000_000
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid window '{window}'") from exc
    try:
        amount = int(window[:-1])
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid window '{window}'") from exc
    multipliers = {
        "s": 1_000_000_000,
        "m": 60 * 1_000_000_000,
        "h": 3600 * 1_000_000_000,
        "d": 86400 * 1_000_000_000,
        "w": 7 * 86400 * 1_000_000_000,
        "y": 365 * 86400 * 1_000_000_000,
    }
    if unit not in multipliers:
        raise HTTPException(status_code=400, detail=f"Unknown window unit '{unit}'")
    return amount * multipliers[unit]
