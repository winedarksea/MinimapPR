"""Per-pair GCC-PHAT lag search window (Rust mirror: ``minimappr-core/src/pair_search_window.rs``).

A pair's true lag is at most ``baseline / c``; one sample covers the peak's
interpolation. A cross-node pair also carries the two node clocks' offset:
a clock error moves the measured lag past ``baseline / c``, so searching
only the physical window would clip a true peak to the window edge (or pick
a sidelobe inside it). The window therefore grows by ``clock_margin_sigma``
times the pair's combined clock 1-sigma (RSS of the two nodes, as
``pair_timing_uncertainty.py`` and the sidecar's pair admission compute it),
capped at ``clock_margin_max_seconds`` so a free-running or unknown clock
cannot widen a short pair's search to seconds of sidelobes. Same-node pairs
share one clock (combined uncertainty 0) and keep the physical window.

Both languages are pinned by ``tests/fixtures/pair_search_window_cases.json``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_CROSS_NODE_CLOCK_MARGIN_SIGMA = 3.0
# 100 ms: covers 3 sigma of two NTP-disciplined clocks (2 ms each) with
# room, and a holdover GPS clock many times over, while a free-running
# clock (50 ms default) is held to ~34 m of extra lag range.
DEFAULT_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS = 0.1
# Rust `pair_max_tau_s` floors the sound speed the same way.
_MINIMUM_SOUND_SPEED_MPS = 1.0


@dataclass(frozen=True, slots=True)
class CrossNodeClockSearchMargin:
    """How far past ``baseline / c`` a cross-node pair's lag search reaches."""

    clock_margin_sigma: float = DEFAULT_CROSS_NODE_CLOCK_MARGIN_SIGMA
    clock_margin_max_seconds: float = DEFAULT_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS

    @classmethod
    def from_settings(cls, settings) -> CrossNodeClockSearchMargin:
        return cls(
            clock_margin_sigma=float(settings.localization_cross_node_clock_margin_sigma),
            clock_margin_max_seconds=float(settings.localization_cross_node_clock_margin_max_seconds),
        )


def pair_clock_margin_seconds(pair_clock_uncertainty_seconds: float, margin: CrossNodeClockSearchMargin | None) -> float:
    """``min(sigma * uncertainty, cap)``; 0 without a margin or a clock uncertainty."""
    if margin is None:
        return 0.0
    uncertainty_seconds = pair_clock_uncertainty_seconds if math.isfinite(pair_clock_uncertainty_seconds) else 0.0
    return min(
        max(margin.clock_margin_sigma, 0.0) * max(uncertainty_seconds, 0.0),
        max(margin.clock_margin_max_seconds, 0.0),
    )


def pair_search_max_tau_seconds(
    *,
    baseline_m: float,
    sound_speed_mps: float,
    sample_rate_hz: int,
    pair_clock_uncertainty_seconds: float = 0.0,
    clock_margin: CrossNodeClockSearchMargin | None = None,
) -> float:
    """``baseline / c + 1 sample + clock margin``, never under one sample."""
    one_sample_seconds = 1.0 / max(int(sample_rate_hz), 1)
    physical_seconds = max(baseline_m, 0.0) / max(sound_speed_mps, _MINIMUM_SOUND_SPEED_MPS) + one_sample_seconds
    return max(
        physical_seconds + pair_clock_margin_seconds(pair_clock_uncertainty_seconds, clock_margin),
        one_sample_seconds,
    )
