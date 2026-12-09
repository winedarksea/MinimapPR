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
    # Audio kept before the matched-filter peak. The channel-sum matched filter
    # peaks on the loudest path, which can be a reflection arriving after the
    # direct path, so the margin bounds the reflection lag the pick survives
    # (60 ms = 20 m of extra path).
    pre_sweep_margin_seconds: float = 0.06
    # Room tail kept after the sweep in each deconvolution segment.
    impulse_response_tail_seconds: float = 0.25
    # Deconvolution band: below ~500 Hz the 5 cm array has no timing resolution
    # and the apex mic is weakest; above 10 kHz the phone speakers roll off.
    deconvolution_band_low_hz: float = 500.0
    deconvolution_band_high_hz: float = 10_000.0
    # Tukey window over the pass band (1.0 = Hann). A brick-wall band gives each
    # arrival sinc sidelobes at -13 dB that ring before it and pass for an
    # earlier arrival; a Hann band keeps them under -31 dB, below the
    # first-arrival threshold, at the cost of a wider main lobe.
    deconvolution_band_tukey_alpha: float = 1.0
    # Tikhonov term as a fraction of the peak sweep power spectrum.
    deconvolution_regularization_fraction: float = 1e-3
    # Only the start of the impulse response can hold the direct path: the
    # pre-sweep margin plus a short span after the matched-filter peak.
    impulse_response_search_seconds: float = 0.08
    # Frequency-domain upsampling of the impulse response (32 kHz x 16 = 2 µs grid).
    upsample_factor: int = 16
    # The direct arrival is the FIRST significant arrival, not the strongest: a
    # reflection can be 5-13 dB louder than a weak direct path (bench 7a). A
    # channel's first arrival is where its impulse response first exceeds
    # max(noise_floor_factor x its noise floor, minimum_fraction x its peak),
    # refined to the local peak just after that crossing.
    # The noise floor is the RMS of the quietest block of this length in the
    # search window: no fixed "pre-arrival" stretch is guaranteed to be empty
    # (the direct path lands anywhere up to the margin before the peak).
    first_arrival_noise_floor_block_seconds: float = 0.001
    first_arrival_noise_floor_factor: float = 10.0
    # Floor on the threshold relative to the channel's peak (-26 dB): reflections
    # up to ~26 dB over the direct path still leave the direct path detectable.
    first_arrival_minimum_fraction_of_peak: float = 0.05
    # After the crossing, the arrival is the largest sample within this span.
    first_arrival_peak_search_seconds: float = 0.2e-3
    # Half width of the window around the first arrival that is cross-correlated
    # between mics: wide enough for every mic's direct arrival (a 5 cm array
    # spans ±150 µs), short enough to exclude the first reflection.
    direct_path_gate_half_width_seconds: float = 0.4e-3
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
    # A yaw is only trusted (``consistent``, ``--apply``) when this many sources
    # agree on it: one source fits itself perfectly at some yaw even when its
    # timing is a reflection's, so a single source cannot check itself.
    minimum_sources_for_consistency: int = 2
    # A source whose own-fit yaw differs from the joint yaw of the OTHER sources
    # by more than this disagrees: a mistimed source (reflection picked) still
    # fits itself well with yaw and elevation free, so only agreement catches it.
    # Bench sources agree within ~4 deg (2026-12-07 round 3); a mispicked
    # reflection moves a source's own yaw by 10+ deg.
    maximum_yaw_disagreement_deg: float = 5.0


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
