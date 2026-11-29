"""Write the per-temporal-unit object position JSON sidecar next to the IAMF file."""

from __future__ import annotations

import json
from pathlib import Path

from minimappr.core.iamf_object_slot import IamfObjectSlot


def _write_iamf_positions_sidecar(
    path: Path,
    positions_per_unit: list[dict[int, dict]],
    slot: IamfObjectSlot | None,
    samples_per_frame: int,
    sample_rate_hz: int,
) -> None:
    payload = {
        "sample_rate_hz": sample_rate_hz,
        "samples_per_frame": samples_per_frame,
        "positions_per_unit": [
            {str(obj_id): pos for obj_id, pos in unit.items()}
            for unit in positions_per_unit
        ],
        "unit_track_ids": slot.unit_track_ids if slot is not None else [],
        "active_ranges": slot.active_ranges if slot is not None else [],
        "handoff_gap_ranges": slot.handoff_gap_ranges if slot is not None else [],
    }
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
