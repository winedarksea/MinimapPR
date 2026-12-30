"""What the operator states about a session: which phones, where they stood, how far speaker is from mic.

Session file (JSON; relative paths are relative to it), written as
``alignment_session.json`` by ``scripts/chirp_lab/run_chirp_lab.py session``::

    {"bundle": "tetras.zip",
     "phones": [{"node_id": "phone-a", "run_directory": "pixel7a",
                 "taped_position_m": [3.0, 4.0, 1.2], "position_std_m": 0.05,
                 "self_path_m": 0.15, "self_path_std_m": 0.01,
                 "speaker_offset_world_m": [0.0, -0.15, 0.0],
                 "phone_minus_true_clock_s": 0.9, "clock_seed_std_s": 0.1}]}

Only ``node_id`` and ``run_directory`` are required. ``self_path_m`` and
``speaker_offset_world_m`` mean what they mean in ``run_manifest.json``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from minimappr.calibration.phone_alignment.alignment_config import ClockSolveConfig
from minimappr.calibration.phone_alignment.phone_gnss_fixes import PhoneGnssFix
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.models import GeoPoint

_MAD_TO_STD = 1.4826
_KNOWN_PHONE_KEYS = frozenset(
    {
        "node_id",
        "run_directory",
        "taped_position_m",
        "position_std_m",
        "self_path_m",
        "self_path_std_m",
        "speaker_offset_world_m",
        "phone_minus_true_clock_s",
        "clock_seed_std_s",
    }
)


class SessionDescriptionError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PhoneSessionEntry:
    node_id: str
    run_directory: Path
    taped_position_m: tuple[float, float, float] | None = None
    position_std_m: float | None = None
    self_path_m: float | None = None
    self_path_std_m: float | None = None
    speaker_offset_world_m: tuple[float, float, float] | None = None
    # Phone wall clock minus true time, e.g. measured against the laptop.
    phone_minus_true_clock_s: float | None = None
    clock_seed_std_s: float | None = None

    def __post_init__(self) -> None:
        if self.taped_position_m is not None and (self.position_std_m is None or not self.position_std_m > 0.0):
            raise SessionDescriptionError(
                f"{self.node_id}: a taped position needs position_std_m > 0 (how good is the tape?)"
            )
        for name in ("self_path_m", "self_path_std_m", "clock_seed_std_s"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0.0):
                raise SessionDescriptionError(f"{self.node_id}: {name} must be positive")
        if (self.phone_minus_true_clock_s is None) != (self.clock_seed_std_s is None):
            raise SessionDescriptionError(
                f"{self.node_id}: give phone_minus_true_clock_s and clock_seed_std_s together"
            )


@dataclass(frozen=True, slots=True)
class PhonePlacementPrior:
    """What is known about a phone's position before any sound is used."""

    source: str  # taped | gnss | unknown
    position_m: NDArray[np.float64]
    std_m: NDArray[np.float64]  # per axis


def _vector3(value: object, what: str) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise SessionDescriptionError(f"{what} must be [x, y, z]")
    try:
        return (float(value[0]), float(value[1]), float(value[2]))
    except (TypeError, ValueError) as exc:
        raise SessionDescriptionError(f"{what} must be three numbers, not {value!r}") from exc


def _phone_entry(raw: object, session_path: Path) -> PhoneSessionEntry:
    if not isinstance(raw, dict):
        raise SessionDescriptionError(f"{session_path}: every phone must be an object, not {raw!r}")
    unknown, missing = set(raw) - _KNOWN_PHONE_KEYS, {"node_id", "run_directory"} - set(raw)
    if unknown or missing:
        problem = f"unknown phone keys {sorted(unknown)}" if unknown else f"a phone lacks {sorted(missing)}"
        raise SessionDescriptionError(f"{session_path}: {problem}")
    try:
        numbers = {
            key: None if raw.get(key) is None else float(raw[key])
            for key in ("position_std_m", "self_path_m", "self_path_std_m", "phone_minus_true_clock_s", "clock_seed_std_s")
        }
    except (TypeError, ValueError) as exc:
        raise SessionDescriptionError(f"{session_path}: {raw['node_id']}: a value is not a number ({exc})") from exc
    return PhoneSessionEntry(
        node_id=str(raw["node_id"]),
        run_directory=session_path.parent / str(raw["run_directory"]),
        taped_position_m=_vector3(raw.get("taped_position_m"), "taped_position_m"),
        speaker_offset_world_m=_vector3(raw.get("speaker_offset_world_m"), "speaker_offset_world_m"),
        **numbers,
    )


def load_session_file(path: Path) -> tuple[Path, list[PhoneSessionEntry]]:
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SessionDescriptionError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("phones"), list):
        raise SessionDescriptionError(f"{path}: needs a bundle and a list of phones (is this a phone's own session.json?)")
    entries = [_phone_entry(raw, path) for raw in payload["phones"]]
    if "bundle" not in payload or not entries:
        raise SessionDescriptionError(f"{path}: needs a bundle and at least one phone")
    return path.parent / str(payload["bundle"]), entries


def phone_placement_prior(
    entry: PhoneSessionEntry,
    fixes: Sequence[PhoneGnssFix],
    frame: LocalCoordinateFrame,
    node_positions_m: NDArray[np.float64],
    config: ClockSolveConfig,
) -> PhonePlacementPrior:
    if entry.taped_position_m is not None:
        return PhonePlacementPrior("taped", np.asarray(entry.taped_position_m), np.full(3, float(entry.position_std_m)))
    node_height_m = float(np.mean(node_positions_m[:, 2]))
    if fixes:
        local = np.asarray(
            [
                frame.geo_to_local(GeoPoint(lat=fix.latitude_deg, lon=fix.longitude_deg, alt_m=frame.origin.alt_m))
                for fix in fixes
            ]
        )
        # Fixes of one session share their error, so more of them do not shrink it.
        accuracy_m = float(np.median([fix.horizontal_accuracy_m for fix in fixes]))
        centre_m = np.median(local[:, :2], axis=0)
        # Fixes that disagree by more than their accuracy (carried phone, poor sky) are worth less than they claim.
        spread_m = _MAD_TO_STD * float(np.median(np.abs(local[:, :2] - centre_m), axis=0).max())
        horizontal_std_m = max(
            accuracy_m / config.gnss_accuracy_radius_per_sigma, spread_m, config.minimum_gnss_position_std_m
        )
        position = np.asarray([centre_m[0], centre_m[1], node_height_m])
        return PhonePlacementPrior(
            "gnss", position, np.asarray([horizontal_std_m, horizontal_std_m, config.height_above_nodes_std_m])
        )
    centre = np.mean(node_positions_m, axis=0)
    unknown = config.unknown_position_std_m
    return PhonePlacementPrior("unknown", centre, np.asarray([unknown, unknown, config.height_above_nodes_std_m]))
