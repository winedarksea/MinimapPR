"""Which buffered sensors take part in a Python-ingest localization solve.

The legacy gate kept a channel when its window RMS cleared one array-wide bar,
``trigger_rms x sensor_energy_threshold_multiplier``. That is a level test,
not a "does this channel carry the event" test: a mic that reads consistently
quieter than its siblings (partly blocked port, weak capsule; the 2026-12-07
tetra's apex mic sat 7-21 dB down in every band yet stayed coherent ~0.7 above
600 Hz) failed it on most events, so most single-node solves fell from the
full_3d tier to 2d on three mics. TDOA needs the event's *timing* on a
channel, which is a property of the channel's own SNR, not of its gain.

Own-floor admission. A channel is also kept when, at the blocks where its
node SIBLINGS show the event, its own block level clears its own admission bar
(``core/sensor_level_tracker.py``: floor + ``event_snr_db`` + fluctuation
allowance). Event SNR is gain-invariant, so no per-channel gain normalisation
is needed (a learned gain cannot tell a weak capsule from a dead one at a quiet
site: both just read low).

Why leave-one-out anchoring, not "the channel's loudest block in the window":
the max over N blocks of a noise-only channel grows with N, so a window-wide
peak test admits more noise-only channels the longer the window (cross-node
spans are seconds long). Here the anchor is the block where the siblings'
floor-normalised energy peaks, and the channel is read only on the anchor
block +- ``event_anchor_radius_blocks`` (one block absorbs an intra-node delay
straddling a block edge). A noise-only channel's own noise is independent of
its siblings' (self-noise is uncorrelated across capsules), so it is tested on
a fixed handful of blocks whatever the window length. A weak but live channel
carries the event exactly where its siblings do. Ambience that is correlated
across a node's capsules (a gust) can admit a live channel during that gust; it
is then a working mic hearing the same field, which is what TDOA needs.

- OR with the legacy bar for admission: a loud source that lasts past the
  floor's rise time (a hovering drone) lifts every floor into itself; the
  legacy bar keeps those channels. So admission never newly blocks an event,
  faint far ones included.
- The one deliberate exclusion: a channel clipping while a sibling on the same
  node is not (overdriven capsule, stuck rail) leaves the solve even when the
  legacy bar or the under-selection fallback would keep it. When every channel
  of a node clips, the source is just loud and close (the 1 m end of the
  range): clipped onsets still time consistently across the array, so dropping
  them all would only push close-range solves down a tier. Clipping needs no
  noise floor, so it applies from a node's first frame (unlike admission).
- A dead channel (self-noise only, or digital silence) shows no excess at its
  siblings' event blocks, so it is not admitted by this path.
- No floor yet (cold start, just after a node reset, replays that write the
  buffer directly) or no sibling with a floor: only the legacy bar admits.

The Rust sidecar has no per-sensor selection at all (it solves every covered
sensor), so this has no sidecar twin. Pure function of a tracker snapshot:
the solve runs it in a worker thread (O(window) numpy per sensor; 24 sensors x
6 s at 48 kHz measured ~30 ms, too long for the event loop the ingest shares).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from minimappr.core.sensor_level_tracker import ChannelNoiseReference, SensorLevelSnapshot, block_sample_count

_DECIBELS_PER_POWER_DECADE = 10.0


def window_block_mean_squares(samples: np.ndarray, block_samples: int) -> np.ndarray:
    """Mean square of each non-overlapping block from sample 0; a remainder is
    covered by one tail block ending at the last sample (overlapping its
    neighbour) so every block has full length and the same noise variance.
    A window no longer than one block is one block."""
    squared = np.square(np.asarray(samples, dtype=np.float64))
    sample_count = squared.size
    if sample_count == 0:
        return np.zeros(0)
    if block_samples >= sample_count:
        return np.array([float(squared.mean())])
    full_block_count = sample_count // block_samples
    mean_squares = squared[: full_block_count * block_samples].reshape(full_block_count, block_samples).mean(axis=1)
    if sample_count % block_samples:
        mean_squares = np.append(mean_squares, float(squared[sample_count - block_samples :].mean()))
    return mean_squares


@dataclass(frozen=True, slots=True)
class SensorParticipationDecision:
    selected_ids: list[str]
    # Kept by the legacy bar or own-floor admission, before clipping exclusion.
    gate_eligible_ids: tuple[str, ...]
    # Kept only because they cleared their own bar (the legacy bar dropped them).
    own_floor_admitted_ids: tuple[str, ...]
    # Every channel clipping while a sibling on its node was not (never solved).
    clipping_fault_ids: frozenset[str]
    # Excess over the channel's floor (dB) at its siblings' event blocks.
    anchored_excess_db_by_sensor: dict[str, float]


def select_participating_sensors(
    *,
    energies: Mapping[str, float],
    windows: Mapping[str, np.ndarray],
    sample_rate_hz: int,
    absolute_threshold_rms: float,
    level_snapshot: SensorLevelSnapshot | None,
    sensor_node_ids: Mapping[str, str],
) -> SensorParticipationDecision:
    """Gate decision, in ``energies`` order. Without a snapshot (gate disabled)
    this is exactly the legacy bar."""
    legacy_selected = {sensor_id for sensor_id, energy in energies.items() if energy > absolute_threshold_rms}
    if level_snapshot is None:
        legacy_ids = [sensor_id for sensor_id in energies if sensor_id in legacy_selected]
        return SensorParticipationDecision(
            selected_ids=legacy_ids,
            gate_eligible_ids=tuple(legacy_ids),
            own_floor_admitted_ids=(),
            clipping_fault_ids=frozenset(),
            anchored_excess_db_by_sensor={},
        )
    sensors_by_node: dict[str, list[str]] = {}
    for sensor_id in energies:
        node_id = sensor_node_ids.get(sensor_id)
        if node_id is not None:
            sensors_by_node.setdefault(node_id, []).append(sensor_id)
    anchored_excess_db_by_sensor: dict[str, float] = {}
    own_floor_admitted: set[str] = set()
    for node_sensor_ids in sensors_by_node.values():
        for sensor_id, (excess_db, admission_excess_db) in _anchored_excess_db(
            node_sensor_ids, windows, sample_rate_hz, level_snapshot
        ).items():
            anchored_excess_db_by_sensor[sensor_id] = excess_db
            if excess_db >= admission_excess_db:
                own_floor_admitted.add(sensor_id)
    clipping_faults = frozenset(
        sensor_id
        for node_sensor_ids in sensors_by_node.values()
        for sensor_id in _clipping_fault_sensor_ids(node_sensor_ids, level_snapshot.clipped_sensor_ids)
    )
    gate_eligible = [sensor_id for sensor_id in energies if sensor_id in legacy_selected or sensor_id in own_floor_admitted]
    selected_ids = [sensor_id for sensor_id in gate_eligible if sensor_id not in clipping_faults]
    return SensorParticipationDecision(
        selected_ids=selected_ids,
        gate_eligible_ids=tuple(gate_eligible),
        own_floor_admitted_ids=tuple(
            sensor_id for sensor_id in selected_ids if sensor_id in own_floor_admitted and sensor_id not in legacy_selected
        ),
        clipping_fault_ids=clipping_faults,
        anchored_excess_db_by_sensor=anchored_excess_db_by_sensor,
    )


def finalize_solve_sensor_selection(
    *,
    decision: SensorParticipationDecision,
    energies: Mapping[str, float],
    reads_every_covered_sensor: bool,
    minimum_sensor_count: int,
) -> tuple[list[str], int]:
    """The solve's sensors after the family override and the under-selection
    fallback, neither of which may re-admit a clipping fault; and how many
    faults that kept out (what the same rules would have chosen without the
    clipping exclusion, minus what they chose)."""
    clean_pool = [sensor_id for sensor_id in energies if sensor_id not in decision.clipping_fault_ids]
    selected = _apply_override_and_fallback(
        decision.selected_ids, clean_pool, energies, reads_every_covered_sensor, minimum_sensor_count
    )
    if not decision.clipping_fault_ids:
        return selected, 0
    without_exclusion = _apply_override_and_fallback(
        list(decision.gate_eligible_ids), list(energies), energies, reads_every_covered_sensor, minimum_sensor_count
    )
    return selected, sum(1 for sensor_id in without_exclusion if sensor_id in decision.clipping_fault_ids)


def triggering_node_sensor_ids(
    *,
    decision: SensorParticipationDecision,
    energies: Mapping[str, float],
    sensor_node_ids: Mapping[str, str],
    triggering_node_id: str,
) -> list[str]:
    """The covered sensors of the node that triggered, for when no sensor clears
    the array-wide bar and too few are covered for the under-selection fallback.
    The trigger already judged that node against its own floor, so a faint call
    on a one-microphone node still reaches the classifier."""
    return [
        sensor_id
        for sensor_id in energies
        if sensor_node_ids.get(sensor_id) == triggering_node_id and sensor_id not in decision.clipping_fault_ids
    ]


def _apply_override_and_fallback(
    gate_selected: list[str],
    pool: list[str],
    energies: Mapping[str, float],
    reads_every_covered_sensor: bool,
    minimum_sensor_count: int,
) -> list[str]:
    # A sustained-narrowband solve keeps every covered sensor (its detector judged the call in band).
    selected = list(pool) if reads_every_covered_sensor else list(gate_selected)
    # Under-selection: keep the strongest sensors a localization attempt needs.
    if len(selected) < minimum_sensor_count and len(pool) >= minimum_sensor_count:
        selected = sorted(pool, key=lambda sensor_id: energies[sensor_id], reverse=True)[:minimum_sensor_count]
    return selected


def _anchored_excess_db(
    node_sensor_ids: list[str],
    windows: Mapping[str, np.ndarray],
    sample_rate_hz: int,
    level_snapshot: SensorLevelSnapshot,
) -> dict[str, tuple[float, float]]:
    """Per referenced channel: (best block excess over its floor within the
    anchor +- radius, its admission excess); the anchor is its siblings'
    floor-normalised energy peak."""
    config = level_snapshot.config
    block_samples = block_sample_count(float(sample_rate_hz), config.event_block_seconds)
    reference_by_sensor: dict[str, ChannelNoiseReference] = {}
    block_mean_squares_by_sensor: dict[str, np.ndarray] = {}
    for sensor_id in node_sensor_ids:
        reference = level_snapshot.noise_reference_by_sensor.get(sensor_id)
        window = windows.get(sensor_id)
        if reference is None or window is None or window.size == 0:
            continue
        reference_by_sensor[sensor_id] = reference
        block_mean_squares_by_sensor[sensor_id] = window_block_mean_squares(window, block_samples)
    if len(block_mean_squares_by_sensor) < 2:
        return {}
    block_count = min(mean_squares.size for mean_squares in block_mean_squares_by_sensor.values())
    floor_normalised = {
        sensor_id: mean_squares[:block_count]
        / 10.0 ** (reference_by_sensor[sensor_id].floor_db / _DECIBELS_PER_POWER_DECADE)
        for sensor_id, mean_squares in block_mean_squares_by_sensor.items()
    }
    node_total = np.sum(np.vstack(list(floor_normalised.values())), axis=0)
    radius = max(0, int(config.event_anchor_radius_blocks))
    minimum_mean_square = config.noise_floor_minimum_rms**2
    anchored_excess_db: dict[str, tuple[float, float]] = {}
    for sensor_id, own in floor_normalised.items():
        anchor = int(np.argmax(node_total - own))
        own_mean_squares = block_mean_squares_by_sensor[sensor_id][max(0, anchor - radius) : anchor + radius + 1]
        best_mean_square = float(own_mean_squares.max())
        if best_mean_square <= minimum_mean_square:
            continue
        reference = reference_by_sensor[sensor_id]
        anchored_excess_db[sensor_id] = (
            _DECIBELS_PER_POWER_DECADE * float(np.log10(best_mean_square)) - reference.floor_db,
            reference.admission_excess_db,
        )
    return anchored_excess_db


def _clipping_fault_sensor_ids(node_sensor_ids: list[str], clipped_sensor_ids: frozenset[str]) -> set[str]:
    """Clipping channels of one node that has an unclipped channel too (see module doc)."""
    clipped = {sensor_id for sensor_id in node_sensor_ids if sensor_id in clipped_sensor_ids}
    return clipped if clipped and len(clipped) < len(node_sensor_ids) else set()


__all__ = [
    "SensorParticipationDecision",
    "finalize_solve_sensor_selection",
    "select_participating_sensors",
    "triggering_node_sensor_ids",
    "window_block_mean_squares",
]
