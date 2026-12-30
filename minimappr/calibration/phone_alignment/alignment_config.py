"""Every threshold, prior width and window of the phone alignment, by stage."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PhoneRecordingConfig:
    """How a phone's own log is read (same thresholds as ``minimappr-sync-spike``)."""

    # Consecutive capture timestamps that disagree with the frame count by more
    # than this are lost audio; HAL timestamps jitter by up to ~5 ms.
    capture_timestamp_step_threshold_seconds: float = 0.015
    # The app confirms a drop one timestamp (1 s) late, so the loss lies at most
    # this far before the frame its capture_gap event names.
    capture_gap_location_window_seconds: float = 3.0
    # Own sweeps are searched this far either side of the logged play time. The
    # log only says where to look; the recording gives the time.
    own_sweep_search_half_window_seconds: float = 0.25
    # Own-sweep intervals that differ from the played-frame intervals by more
    # than this, and stay different, mean playback or capture slipped in between.
    own_interval_step_tolerance_seconds: float = 100e-6
    # Runs of exact digital zero this long are audio the WAV writer never got.
    missing_audio_zero_run_seconds: float = 0.010
    # Timestamps run a little ahead of the file; more than this and it was cut short.
    reported_missing_end_seconds: float = 2.0


@dataclass(frozen=True, slots=True)
class SweepDetectionConfig:
    """Coarse detection against the local noise floor.

    ``sweep_direct_path_arrivals.locate_sweep_starts`` thresholds against the
    loudest sweep in the recording; a phone hears itself 40-60 dB louder than a
    distant phone, so that rule would drop every faint sweep.
    """

    noise_block_seconds: float = 1.0
    # Peak over the block's robust noise RMS. A 2-minute recording holds ~7e5
    # independent samples, so Gaussian noise alone reaches ~5.
    minimum_peak_to_noise_ratio: float = 8.0
    minimum_separation_seconds: float = 0.06
    # A detection within one sweep length of a louder one and below this
    # fraction of its amplitude is the louder one's side lobe. The 0.2 s sweep's
    # own lobes reach 0.03; a phone speaker and room raised them to 0.11 (measured).
    side_lobe_fraction_of_peak: float = 0.15
    fft_block_samples: int = 1 << 17


@dataclass(frozen=True, slots=True)
class ArrivalTimingConfig:
    """Direct-path timing of one sweep in one channel."""

    # Audio searched before the coarse peak: a reflection may be the louder
    # path, and 30 ms is 10 m of extra path.
    search_before_seconds: float = 0.030
    search_after_seconds: float = 0.010
    segment_padding_seconds: float = 0.050
    # Another phone's echoes this long after its sweep still hide a fainter
    # sweep's direct path (70 m of extra path); such arrivals are not used.
    overlapping_echo_seconds: float = 0.200
    deconvolution_regularization_fraction: float = 1e-3
    # Tukey taper over the sweep band: low side lobes, so ringing before the
    # main lobe is not an earlier arrival.
    band_tukey_alpha: float = 1.0
    impulse_response_sample_rate_hz: float = 48_000.0
    # An arrival must exceed both limits; side lobes stay under the second one.
    first_arrival_noise_factor: float = 5.0
    first_arrival_fraction_of_peak: float = 0.10
    # Model fit window around the direct path.
    fit_before_seconds: float = 0.6e-3
    fit_after_seconds: float = 0.9e-3
    maximum_paths: int = 3
    # An extra path is kept only if it removes this fraction of the misfit
    # energy and the misfit was above the noise: otherwise it only adds variance.
    minimum_misfit_reduction_fraction: float = 0.5
    misfit_to_noise_ratio_for_extra_path: float = 2.0
    maximum_fit_iterations: int = 30
    maximum_step_halvings: int = 6
    delay_convergence_seconds: float = 1e-9
    # Added in quadrature: jitter the noise model does not know.
    arrival_std_floor_seconds: float = 2e-6


@dataclass(frozen=True, slots=True)
class SweepIdentificationConfig:
    """Which heard sweep belongs to which phone and emission."""

    # Phone wall clocks are often a second or more off; only a seed.
    wall_clock_seed_std_seconds: float = 1.5
    # Further off than this the clock is simply wrong, and every such offset is
    # equally unlikely: the seed's cost stops growing here.
    seed_search_sigma: float = 3.5
    # Flight time is the same for every sweep of one path, so one path's sweeps
    # agree this well; where they lie may be off by the position priors too.
    base_match_tolerance_seconds: float = 0.008
    match_tolerance_position_sigma: float = 3.0
    maximum_match_tolerance_seconds: float = 0.150
    minimum_votes: int = 3
    minimum_vote_fraction: float = 0.4
    # The earliest run of sweeps this complete, relative to the best, is the
    # direct path; a fuller but later run is its echo.
    earliest_run_vote_fraction: float = 0.8
    # Two explanations that share this fraction of matched sweeps are the same one.
    same_explanation_fraction: float = 0.5
    # A run of leftover sweeps this complete shows a phone "not heard" there was heard.
    unexplained_run_fraction: float = 0.6
    maximum_candidates_per_phone: int = 16
    # Clocks beyond the seed's reach that are tried as well, best first.
    maximum_far_candidates_per_phone: int = 8
    beam_width: int = 256
    # Log-likelihood costs: P(miss) and P(unexplained sweep-like sound) ~ 0.1.
    missed_sweep_cost: float = 2.3
    unexplained_detection_cost: float = 2.3
    # A phone out of a receiver's hearing costs this once, not once per sweep.
    inaudible_pair_cost: float = 4.0
    # A detection this soon after another one is its echo, not a sweep.
    echo_window_seconds: float = 0.4
    pair_timing_std_floor_seconds: float = 0.004
    # Around its own sweep a phone hears nobody else: from this long before it
    # (sweeps last 50 ms and the detector's window reaches further)...
    own_sweep_masks_before_seconds: float = 0.100
    # ...until its own echoes are over.
    own_sweep_masks_after_seconds: float = 0.400
    # Two sweeps closer than this at one receiver give one detection.
    merged_sweeps_seconds: float = 0.110
    # The winner must beat every different explanation by this log-likelihood.
    minimum_log_likelihood_margin: float = 5.0


@dataclass(frozen=True, slots=True)
class ClockSolveConfig:
    """Priors, checks and limits of the joint clock and position solve."""

    sample_rate_offset_std_ppm: float = 200.0
    # Crystal warming: change of the rate offset over the session.
    sample_rate_change_std_ppm_per_minute: float = 0.05
    # Unmodelled reflection and speaker/mic response per phone-receiver path.
    # Phones do not move, so it does not average out over sweeps.
    path_bias_std_seconds: float = 30e-6
    # Default speaker-to-own-mic distance when the session does not state one.
    default_own_path_m: float = 0.08
    default_own_path_std_m: float = 0.05
    # Temperature error: a live reading elsewhere on site / no reading at all.
    live_temperature_std_c: float = 2.0
    fallback_temperature_std_c: float = 12.0
    horizontal_wind_std_mps: float = 1.5
    # Node position error to assume when the bundle states none (reported as such).
    unstated_operator_position_std_m: float = 0.1
    unstated_node_position_std_m: float = 3.0
    # A phone with neither tape nor GNSS starts anywhere within hearing range.
    unknown_position_std_m: float = 300.0
    # Android horizontal accuracy is the 68 % radius: 1.51 sigma per axis.
    gnss_accuracy_radius_per_sigma: float = 1.51
    minimum_gnss_position_std_m: float = 1.0
    # GNSS height (ellipsoid) and site height (often sea level) differ by tens of
    # metres, so a phone's height comes from the nodes, this loosely.
    height_above_nodes_std_m: float = 3.0
    minimum_shared_sweeps: int = 3
    # Only a tetra whose own clock is at least this good can carry GPS time.
    maximum_reference_clock_std_seconds: float = 200e-6
    # One mistake the arrivals might not expose: a blocked direct sound's detour,
    # or a wrongly taped or entered position (1-sigma).
    undetected_excess_path_std_m: float = 0.5
    # A clock that would take on more than this fraction of it is unchecked, and
    # its stated error grows by what it would take on.
    unchecked_clock_error_fraction: float = 0.5
    # An offset the fit leaves less certain than this is reported as undetermined.
    maximum_determined_clock_std_seconds: float = 1e-3
    maximum_determined_position_std_m: float = 2.0
    # A posterior above this fraction of its prior says only what the prior said.
    prior_only_std_fraction: float = 0.9
    # Contradiction test on the path biases, and leave-one-path-out repair.
    contradiction_probability: float = 1e-3
    repaired_probability: float = 0.05
    # Accepted, but a mistake too small to be sure of is likely: nothing counts as checked.
    doubtful_probability: float = 0.05
    repair_cost_advantage: float = 9.0
    # Sweeps of one path further than this from its trend are mistimed.
    sweep_outlier_mad_factor: float = 6.0
    sweep_outlier_floor_seconds: float = 40e-6
    maximum_iterations: int = 60
    alternative_start_count: int = 12
    alternative_cost_margin: float = 9.0


@dataclass(frozen=True, slots=True)
class MergedBundleConfig:
    output_frame_seconds: float = 0.020
    # Phone audio is oversampled before cubic interpolation onto GPS time.
    interpolation_oversampling: int = 4
    interpolation_chunk_seconds: float = 5.0
    interpolation_margin_samples: int = 256


@dataclass(frozen=True, slots=True)
class PhoneAlignmentConfig:
    recording: PhoneRecordingConfig = field(default_factory=PhoneRecordingConfig)
    detection: SweepDetectionConfig = field(default_factory=SweepDetectionConfig)
    timing: ArrivalTimingConfig = field(default_factory=ArrivalTimingConfig)
    identification: SweepIdentificationConfig = field(default_factory=SweepIdentificationConfig)
    solve: ClockSolveConfig = field(default_factory=ClockSolveConfig)
    merged_bundle: MergedBundleConfig = field(default_factory=MergedBundleConfig)
