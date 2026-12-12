"""C8 spike self-check: the time-scale grid on an analytic moving source with a known lag ramp.

Renders a sum of random tones from a straight-line flyby onto two nodes 40 m apart (exact
propagation delay per sample, no simulator), then checks, per window centre, that:

* the grid recovers the truth rate d(tau)/d(t_b) and the lag referenced to b's arrival;
* the raw stretched lag equals the lag referenced to a's arrival (so returning it unscaled
  would be wrong by tau * rate against the b-referenced truth);
* stretch ``1 + rate`` beats ``1 / (1 - rate)`` when rate is d(tau)/d(t_b);
* the pre-fix grid (|rate| <= 0.08, coarse 0.004, one refine candidate) misses windows the
  corrected grid gets.

Run through ``drone_doppler_cross_node_gcc.py --synthetic-check``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from drone_doppler_cross_node_gcc import (
    SpikeConfig,
    stretched_window_samples,
    time_scale_grid_lag,
    truth_lag_s,
    window_samples,
)
from minimappr.core.localization import gcc_phat
from minimappr.core.localization_band_policy import tukey_taper


@dataclass(frozen=True)
class SyntheticCheckConfig:
    sample_rate_hz: int = 48_000
    sound_speed_mps: float = 343.0
    tone_count: int = 400
    tone_band_hz: tuple[float, float] = (100.0, 8_000.0)
    random_seed: int = 1
    node_separation_m: float = 40.0
    source_speed_mps: float = 25.0
    source_altitude_m: float = 10.0
    # Closest-approach offsets from the baseline: 20 m peaks near |rate| 0.10, 60 m near 0.046.
    flyby_offsets_m: tuple[float, ...] = (20.0, 60.0)
    duration_seconds: float = 12.0
    centres_seconds: tuple[float, ...] = (4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0)
    emission_iterations: int = 8
    truth_rate_half_step_seconds: float = 0.05
    # The grid as first committed, for the before/after line.
    prefix_rate_max: float = 0.08
    prefix_coarse_rate_step: float = 0.004
    prefix_fine_rate_step: float = 0.0005


def render_node(node_position, trajectory, check: SyntheticCheckConfig, tones) -> np.ndarray:
    frequencies_hz, phases = tones
    arrival_s = np.arange(int(check.duration_seconds * check.sample_rate_hz)) / check.sample_rate_hz
    path = np.array(trajectory)
    emitted_s = arrival_s.copy()
    for _ in range(check.emission_iterations):
        position = np.stack([np.interp(emitted_s, path[:, 0], path[:, axis]) for axis in (1, 2, 3)], axis=1)
        emitted_s = arrival_s - np.linalg.norm(position - node_position, axis=1) / check.sound_speed_mps
    signal = np.zeros_like(emitted_s)
    for frequency_hz, phase in zip(frequencies_hz, phases):
        signal += np.cos(2 * np.pi * frequency_hz * emitted_s + phase)
    return signal


def single_stretch(signal_a, signal_b, centre_s, stretch, max_lag_s, config: SpikeConfig, check: SyntheticCheckConfig):
    taper = config.cross_node_taper_fraction
    stretched = tukey_taper(
        stretched_window_samples(signal_a, check.sample_rate_hz, centre_s, config.window_seconds, stretch - 1.0), taper
    )
    reference = tukey_taper(window_samples(signal_b, check.sample_rate_hz, centre_s, config.window_seconds), taper)
    return gcc_phat(
        stretched, reference, check.sample_rate_hz, max_lag_s,
        band_hz=config.cross_node_band_hz, phat_beta=config.cross_node_phat_beta,
    )


def run_synthetic_check(config: SpikeConfig, check: SyntheticCheckConfig = SyntheticCheckConfig()) -> None:
    rng = np.random.default_rng(check.random_seed)
    tones = (rng.uniform(*check.tone_band_hz, check.tone_count), rng.uniform(0, 2 * np.pi, check.tone_count))
    node_a, node_b = np.zeros(3), np.array([check.node_separation_m, 0.0, 0.0])
    max_lag_s = check.node_separation_m / check.sound_speed_mps + config.max_lag_margin_samples / check.sample_rate_hz
    prefix_config = replace(
        config, rate_max=check.prefix_rate_max, coarse_rate_step=check.prefix_coarse_rate_step,
        fine_rate_step=check.prefix_fine_rate_step, fine_candidate_count=1,
    )
    half_flight_m = check.source_speed_mps * check.duration_seconds / 2
    centre_x_m = check.node_separation_m / 2
    print("offset  t    truth_rate  tau_b_ms  tau_a_ms | grid rate / err_b_ms / q | raw-lag err_b_ms | "
          "q(1+r) q(1/(1-r)) | prefix-grid rate / err_b_ms / q")
    for offset_m in check.flyby_offsets_m:
        trajectory = [
            [0.0, centre_x_m - half_flight_m, offset_m, check.source_altitude_m],
            [check.duration_seconds, centre_x_m + half_flight_m, offset_m, check.source_altitude_m],
        ]
        signal_a = render_node(node_a, trajectory, check, tones)
        signal_b = render_node(node_b, trajectory, check, tones)

        def truth(arrival_at_b_s):
            return truth_lag_s(trajectory, node_a, node_b, arrival_at_b_s, check.sound_speed_mps, config)

        for centre_s in check.centres_seconds:
            step = check.truth_rate_half_step_seconds
            tau_b = truth(centre_s)
            rate = (truth(centre_s + step) - truth(centre_s - step)) / (2 * step)
            # Lag of the sound reaching a at the centre: b-arrival t with t + tau(t) = centre.
            arrival_at_b_s = centre_s
            for _ in range(config.emission_time_iterations):
                arrival_at_b_s = centre_s - truth(arrival_at_b_s)
            tau_a = truth(arrival_at_b_s)
            lag_s, quality, grid_rate = time_scale_grid_lag(
                signal_a, signal_b, check.sample_rate_hz, centre_s, max_lag_s, config
            )
            prefix_lag_s, prefix_quality, prefix_rate = time_scale_grid_lag(
                signal_a, signal_b, check.sample_rate_hz, centre_s, max_lag_s, prefix_config
            )
            _, quality_plus = single_stretch(signal_a, signal_b, centre_s, 1.0 + rate, max_lag_s, config, check)
            _, quality_inverse = single_stretch(signal_a, signal_b, centre_s, 1.0 / (1.0 - rate), max_lag_s, config, check)
            print(
                f"{offset_m:5.0f} {centre_s:4.1f}  {rate:+.4f}  {tau_b * 1e3:+8.2f}  {tau_a * 1e3:+8.2f} | "
                f"{grid_rate:+.4f} / {(lag_s - tau_b) * 1e3:+6.2f} / {quality:.2f} | "
                f"{(lag_s / (1 + grid_rate) - tau_b) * 1e3:+6.2f} | {quality_plus:.2f} {quality_inverse:.2f} | "
                f"{prefix_rate:+.4f} / {(prefix_lag_s - tau_b) * 1e3:+7.2f} / {prefix_quality:.2f}"
            )
