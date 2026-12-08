"""Tunables for the swept-sine node heading calibration (no magic numbers in the math)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SweepImpulseResponseConfig:
    """How sweeps are found, deconvolved and timed.

    Values are the bench-proven ones from the 2026-12-07 tetra session
    (``data/live_test/2026-12-07_tetra_phones/findings.md``).
    """

    # Sample rate the reference sweep .npy was generated at (make_sweep: 48 kHz).
    reference_sample_rate_hz: int = 48_000
    # A matched-filter peak counts as a sweep above this fraction of the loudest.
    sweep_detection_threshold_fraction: float = 0.3
    # Sweeps in the stimulus are 1.5 s apart; closer peaks are one sweep's sidelobes.
    minimum_sweep_separation_seconds: float = 0.4
    # Audio kept before the matched-filter peak so the direct arrival is not cut.
    pre_sweep_margin_seconds: float = 0.01
    # Room tail kept after the sweep in each deconvolution segment.
    impulse_response_tail_seconds: float = 0.25
    # Deconvolution band: below ~500 Hz the 5 cm array has no timing resolution
    # and the apex mic is weakest; above 10 kHz the phone speakers roll off.
    deconvolution_band_low_hz: float = 500.0
    deconvolution_band_high_hz: float = 10_000.0
    # Tikhonov term as a fraction of the peak sweep power spectrum.
    deconvolution_regularization_fraction: float = 1e-3
    # Only the start of the impulse response can hold the direct path.
    impulse_response_search_seconds: float = 0.05
    # Frequency-domain upsampling of the impulse response (32 kHz x 16 = 2 µs grid).
    upsample_factor: int = 16
    # A channel's direct arrival is its first sample reaching this fraction of
    # that channel's impulse-response peak: the FIRST strong arrival, not the
    # strongest, since a reflection off a wall can be louder than the direct path.
    first_arrival_fraction_of_peak: float = 0.5
    # Half width of the window around the first arrival that is cross-correlated
    # between mics: wide enough for every mic's direct arrival (a 5 cm array
    # spans ±150 µs), short enough to exclude the first reflection.
    direct_path_gate_half_width_seconds: float = 0.25e-3
    direct_path_gate_tukey_alpha: float = 0.4


@dataclass(frozen=True, slots=True)
class HeadingFitConfig:
    """Arrival-time model and the joint yaw fit."""

    # Indoor bench default. The server's weather-derived speed of sound is for
    # outdoor air, so it is wrong for a heated room (TODO.md, 2026-12-07).
    speed_of_sound_mps: float = 343.0
    # Each source's elevation is fitted freely within ± this bound.
    elevation_search_limit_deg: float = 45.0
    yaw_grid_step_deg: float = 0.5
    elevation_grid_step_deg: float = 1.0
    azimuth_grid_step_deg: float = 0.5
    # A source whose own best fit (any yaw) leaves more RMS arrival residual
    # than this is rejected: good direct paths fit to ~0.5 µs, a blocked port
    # or a weak direct path under a louder reflection fits to 30+ µs.
    maximum_source_fit_rms_microseconds: float = 5.0
    # Sources needing fewer clean sweeps than this are rejected.
    minimum_sweeps_per_source: int = 1


@dataclass(frozen=True, slots=True)
class BenchSweepStimulus:
    """The bench stimulus sweep (``stim/sweep_single.npy`` from the 2026-12-07 session's make_sweep.py).

    The played file repeats it 4 times, 1 s apart, after 0.5 s of silence.
    """

    sample_rate_hz: int = 48_000
    duration_seconds: float = 0.5
    start_frequency_hz: float = 300.0
    end_frequency_hz: float = 12_000.0
    fade_seconds: float = 0.01
    amplitude: float = 0.7
