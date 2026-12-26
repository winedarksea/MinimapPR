"""Encoding and decoding of the JSON text columns."""

from __future__ import annotations

import json
import math
from typing import Any


def finite_only(value: Any) -> Any:
    """Replace non-finite floats with None so the result is valid JSON.

    ``json.dumps`` emits bare ``Infinity``/``NaN`` tokens, which are a Python
    extension and not JSON: ``serde_json`` (the Rust frontend and sidecar) and
    ``JSON.parse`` both reject them. Omni detections carry ``gdop=inf`` by
    design, so this reached the great majority of stored feature summaries.
    ``null`` is the honest encoding — the value is not a finite number.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite_only(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_only(item) for item in value]
    return value


def json_dumps(value: Any) -> str:
    return json.dumps(
        finite_only(value), separators=(",", ":"), sort_keys=True, allow_nan=False
    )


def json_loads(raw: str | None, fallback: Any) -> Any:
    if raw is None:
        return fallback
    try:
        return json.loads(raw)
    except ValueError:
        # Also raised for an integer of more digits than Python converts.
        return fallback


def json_object(raw: str | None) -> dict[str, Any]:
    """The stored object; empty for an unreadable column or another JSON type, so one bad row cannot fail a list."""
    value = json_loads(raw, None)
    return value if isinstance(value, dict) else {}
