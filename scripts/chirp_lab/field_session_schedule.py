"""Time slots for N phones sweeping on one shared clock (pure; standard library only).

Every phone plays once per period at its own offset. A slot holds the sweep, its flight to the farthest
receiver, the echo tail and the error of the phones' measured clock offsets, so no receiver ever hears
two sweeps at once.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

SPEED_OF_SOUND_M_PER_S = 343.0
MILLISECONDS_PER_SECOND = 1000


@dataclass(frozen=True)
class SweepParameters:
    """0.4-3.2 kHz is what the tetra arrays localize."""

    kind: str = "updown_hfm"
    band_low_hz: float = 400.0
    band_high_hz: float = 3_200.0
    duration_s: float = 0.2
    level_dbfs: float = -6.0


@dataclass(frozen=True)
class SessionTiming:
    capture_length_s: float = 120.0
    # Farthest phone-to-receiver path the slots allow for.
    maximum_travel_distance_m: float = 200.0
    echo_tail_s: float = 0.5
    # Adb clock-offset error (half a round trip) plus audio timestamp error.
    clock_uncertainty_guard_s: float = 0.1
    minimum_period_s: float = 4.0
    # Time allowed for `am start` and the audio start of each phone.
    phone_start_allowance_s: float = 3.0
    sweep_lead_s: float = 3.0
    # The server stops a capture itself at its requested length; end this much before that.
    server_stop_margin_s: float = 3.0
    # A phone nobody stops (laptop died, cable pulled) stops itself this long after the plan.
    dead_man_grace_s: float = 60.0

    @property
    def travel_time_s(self) -> float:
        return self.maximum_travel_distance_m / SPEED_OF_SOUND_M_PER_S


@dataclass(frozen=True)
class SlotPlan:
    period_ms: int
    slot_length_s: float
    slot_offsets_ms: tuple[int, ...]
    emissions_per_phone: int
    # Seconds after the shared anchor at which the last sweep has reached the farthest receiver.
    end_after_anchor_s: float

    def to_manifest(self) -> dict:
        return asdict(self)


def phone_start_budget_s(phone_count: int, timing: SessionTiming) -> float:
    """From "phones are being started" to the first sweep."""
    return phone_count * timing.phone_start_allowance_s + timing.sweep_lead_s


def plan_slots(phone_count: int, sweep: SweepParameters, timing: SessionTiming, available_s: float) -> SlotPlan:
    """`available_s`: from the anchor to the latest moment the capture may still be needed."""
    if phone_count < 1:
        raise ValueError("a session needs at least one phone")
    slot_length_s = sweep.duration_s + timing.travel_time_s + timing.echo_tail_s + timing.clock_uncertainty_guard_s
    period_ms = math.ceil(max(phone_count * slot_length_s, timing.minimum_period_s) * MILLISECONDS_PER_SECOND)
    offsets = tuple(index * period_ms // phone_count for index in range(phone_count))
    tail_s = sweep.duration_s + timing.travel_time_s + timing.echo_tail_s
    last_offset_s = offsets[-1] / MILLISECONDS_PER_SECOND
    period_s = period_ms / MILLISECONDS_PER_SECOND
    emissions = math.floor((available_s - last_offset_s - tail_s) / period_s) + 1
    if emissions < 1:
        raise ValueError(
            f"{timing.capture_length_s:.0f} s of capture cannot hold one sweep from each of {phone_count} phones: "
            "lengthen --capture-seconds"
        )
    return SlotPlan(period_ms, slot_length_s, offsets, emissions, (emissions - 1) * period_s + last_offset_s + tail_s)
