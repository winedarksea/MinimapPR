//! Tests for `render_mvdr`: per-bug regressions (loaded inverse, signed bins,
//! request geometry / loading) plus the shared signal helpers; the two-source
//! acceptance lives in `render_mvdr_two_source_tests.rs`.

use super::render_mvdr_weights::*;
use super::*;
use rustfft::num_complex::Complex as RustFftComplex;

const ACCEPTANCE_SAMPLE_RATE_HZ: u32 = 48_000;

// ── signal helpers ───────────────────────────────────────────────────────────

/// Deterministic uniform noise in [-amplitude, amplitude] (xorshift64).
fn deterministic_noise(length: usize, seed: u64, amplitude: f32) -> Vec<f32> {
    let mut state = seed.max(1);
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
            ((unit * 2.0 - 1.0) as f32) * amplitude
        })
        .collect()
}

fn azimuth_elevation_unit(azimuth_deg: f64, elevation_deg: f64) -> [f64; 3] {
    let (az, el) = (azimuth_deg.to_radians(), elevation_deg.to_radians());
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

/// Exact fractional-delay far-field capture (circular, via full-length FFT):
/// each mic gets the source delayed by its centroid-relative arrival delay.
fn simulate_far_field_capture(
    source: &[f32],
    direction_unit: [f64; 3],
    mic_positions_m: &[[f32; 3]],
    sample_rate_hz: u32,
) -> Vec<Vec<f32>> {
    let length = source.len();
    let mut planner = rustfft::FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(length);
    let ifft = planner.plan_fft_inverse(length);
    let mut spectrum: Vec<RustFftComplex<f64>> = source
        .iter()
        .map(|&s| RustFftComplex::new(s as f64, 0.0))
        .collect();
    fft.process(&mut spectrum);
    let (centered, _) = centroid_relative_positions(mic_positions_m);
    centered
        .iter()
        .map(|position| {
            let mut delayed = spectrum.clone();
            for (bin, value) in delayed.iter_mut().enumerate() {
                if length % 2 == 0 && bin == length / 2 {
                    *value = RustFftComplex::new(0.0, 0.0);
                    continue;
                }
                let frequency = signed_bin_frequency_hz(bin, length, sample_rate_hz as f64);
                let steering = far_field_steering_vector(
                    direction_unit,
                    std::slice::from_ref(position),
                    frequency,
                    MVDR_RENDER_CONFIG.speed_of_sound_mps,
                )[0];
                *value *= steering;
            }
            ifft.process(&mut delayed);
            delayed
                .iter()
                .map(|v| (v.re / length as f64) as f32)
                .collect()
        })
        .collect()
}

fn add_channels(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<Vec<f32>> {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + q).collect())
        .collect()
}

/// Power of `signal[trim..len-trim]` in [low_hz, high_hz).
fn band_power(signal: &[f32], trim: usize, sample_rate_hz: u32, low_hz: f64, high_hz: f64) -> f64 {
    let segment = &signal[trim..signal.len() - trim];
    let length = segment.len();
    let mut planner = rustfft::FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(length);
    let mut spectrum: Vec<RustFftComplex<f64>> = segment
        .iter()
        .map(|&s| RustFftComplex::new(s as f64, 0.0))
        .collect();
    fft.process(&mut spectrum);
    (0..=length / 2)
        .filter(|&bin| {
            let f = signed_bin_frequency_hz(bin, length, sample_rate_hz as f64);
            f >= low_hz && f < high_hz
        })
        .map(|bin| spectrum[bin].norm_sqr())
        .sum()
}

fn ratio_db(numerator: f64, denominator: f64) -> f64 {
    10.0 * (numerator / denominator).log10()
}

fn fixed_waypoint(direction_unit: [f64; 3], centroid: [f64; 3]) -> Vec<TrajectoryWaypoint> {
    // 10 m out along the direction, expressed in the node-local frame.
    vec![TrajectoryWaypoint {
        sample_offset: 0,
        position_m: [
            (centroid[0] + 10.0 * direction_unit[0]) as f32,
            (centroid[1] + 10.0 * direction_unit[1]) as f32,
            (centroid[2] + 10.0 * direction_unit[2]) as f32,
        ],
    }]
}

fn request(
    channels: Vec<Vec<f32>>,
    trajectory: Vec<TrajectoryWaypoint>,
    options: MvdrRenderOptions,
) -> MvdrRenderRequest {
    MvdrRenderRequest {
        channels,
        sample_rate_hz: ACCEPTANCE_SAMPLE_RATE_HZ,
        trajectory,
        fade_samples: Some(1),
        options,
    }
}

// ── legacy behaviour ─────────────────────────────────────────────────────────

#[test]
fn empty_input_returns_empty() {
    let output = render_mvdr(request(vec![vec![]; 4], vec![], Default::default())).unwrap();
    assert!(output.samples.is_empty());
}

#[test]
fn silence_in_silence_out_uses_absolute_floor() {
    let trajectory = fixed_waypoint([1.0, 0.0, 0.0], [0.0; 3]);
    let output = render_mvdr(request(
        vec![vec![0.0; 4096]; 4],
        trajectory,
        Default::default(),
    ))
    .unwrap();
    assert_eq!(output.samples.len(), 4096);
    assert!(output.samples.iter().all(|s| s.abs() < 1e-6));
    assert!(output.diagnostics.bins_on_absolute_loading_floor > 0);
}

#[test]
fn digital_silence_after_loud_audio_renders_instead_of_failing() {
    // Sliding-sum residue after a loud tone must not leave an indefinite covariance
    // over the zero-filled tail (it used to fail the whole render in Cholesky).
    let rate = ACCEPTANCE_SAMPLE_RATE_HZ as usize;
    let channels: Vec<Vec<f32>> = (0..4)
        .map(|channel| {
            (0..3 * rate)
                .map(|n| {
                    if n < rate {
                        0.9 * (2.0 * std::f32::consts::PI * 1000.0 * n as f32 / rate as f32 + channel as f32).sin()
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    let output = render_mvdr(request(channels, fixed_waypoint([1.0, 0.0, 0.0], [0.0; 3]), Default::default())).unwrap();
    assert!(output.samples[2 * rate..].iter().all(|sample| sample.abs() < 1e-6));
}

#[test]
fn output_length_matches_input_and_slew_stays_finite() {
    for n in [512, 1024, 1600, 8000] {
        let channels = (0..4)
            .map(|ch| deterministic_noise(n, 7 + ch, 0.3))
            .collect();
        let trajectory = (0..20)
            .map(|i| TrajectoryWaypoint {
                sample_offset: i * n / 20,
                position_m: if i % 2 == 0 {
                    [1.0, 0.0, 0.0]
                } else {
                    [-1.0, 0.0, 0.0]
                },
            })
            .collect();
        let output = render_mvdr(request(channels, trajectory, Default::default())).unwrap();
        assert_eq!(output.samples.len(), n);
        assert!(output.samples.iter().all(|s| s.is_finite()));
    }
}

// ── bug 1: loaded inverse (old code dropped a 1/reg factor) ──────────────────

#[test]
fn loaded_rank_one_solve_matches_sherman_morrison() {
    let snapshot = [
        Complex64::new(0.7, -0.2),
        Complex64::new(-0.1, 0.4),
        Complex64::new(0.3, 0.3),
        Complex64::new(-0.5, 0.05),
    ];
    let steering = far_field_steering_vector(
        [0.0, 1.0, 0.0],
        &centroid_relative_positions(&SIRITH_MIC_POSITIONS_M).0,
        3_000.0,
        MVDR_RENDER_CONFIG.speed_of_sound_mps,
    );
    let loading = 1e-3;
    let mut covariance = SpatialCovarianceMatrix::zeros(4);
    covariance.accumulate_outer_product(&snapshot, 1.0);
    for i in 0..4 {
        covariance.entries[i * 4 + i] += Complex64::new(loading, 0.0);
    }
    let solved = hermitian_positive_definite_solve(&covariance, &steering).unwrap();
    // (dI + x x^H)^-1 d = d/l - x (x^H d) / (l^2 (1 + x^H x / l)); the old
    // renderer used 1/l instead of 1/l^2 on the second term.
    let x_h_d: Complex64 = snapshot
        .iter()
        .zip(&steering)
        .map(|(x, d)| x.conj() * d)
        .sum();
    let x_h_x: f64 = snapshot.iter().map(|x| x.norm_sqr()).sum();
    for i in 0..4 {
        let expected = steering[i] / loading
            - snapshot[i] * x_h_d / (loading * loading * (1.0 + x_h_x / loading));
        assert!((solved[i] - expected).norm() < 1e-9 * expected.norm().max(1.0));
    }
    // Residual check: A z == d.
    for row in 0..4 {
        let reconstructed: Complex64 = (0..4).map(|c| covariance.at(row, c) * solved[c]).sum();
        assert!((reconstructed - steering[row]).norm() < 1e-9);
    }
}

#[test]
fn mvdr_weights_are_distortionless() {
    let centered = centroid_relative_positions(&SIRITH_MIC_POSITIONS_M).0;
    let steering = far_field_steering_vector([0.6, 0.8, 0.0], &centered, 4_000.0, 343.2);
    let interferer = far_field_steering_vector([-0.8, 0.6, 0.0], &centered, 4_000.0, 343.2);
    let mut covariance = SpatialCovarianceMatrix::zeros(4);
    covariance.accumulate_outer_product(&interferer, 1.0);
    let (loaded, _) = diagonally_loaded_covariance(&covariance, 1e-2, 1e-12);
    let weights = mvdr_weights(&loaded, &steering).unwrap();
    let response = apply_beam_weights(&weights, &steering);
    assert!((response - Complex64::new(1.0, 0.0)).norm() < 1e-9);
}

// ── bug 2: signed (not folded) bin frequencies ───────────────────────────────

#[test]
fn signed_bin_frequencies_cover_negative_half() {
    assert_eq!(signed_bin_frequency_hz(0, 512, 48_000.0), 0.0);
    assert_eq!(signed_bin_frequency_hz(256, 512, 48_000.0), 24_000.0);
    assert_eq!(signed_bin_frequency_hz(257, 512, 48_000.0), -23_906.25);
    assert_eq!(signed_bin_frequency_hz(511, 512, 48_000.0), -93.75);
}

#[test]
fn steering_is_conjugate_symmetric_for_fractional_delays() {
    let centered = centroid_relative_positions(&SIRITH_MIC_POSITIONS_M).0;
    let direction = azimuth_elevation_unit(37.0, 12.0);
    for bin in [3usize, 40, 100, 255] {
        let positive = far_field_steering_vector(
            direction,
            &centered,
            signed_bin_frequency_hz(bin, 512, 48_000.0),
            343.2,
        );
        let mirrored = far_field_steering_vector(
            direction,
            &centered,
            signed_bin_frequency_hz(512 - bin, 512, 48_000.0),
            343.2,
        );
        for (p, m) in positive.iter().zip(&mirrored) {
            assert!((p.conj() - m).norm() < 1e-12, "bin {bin}: {p} vs {m}");
        }
        // The folded frequency (bin * fs / N) the old code used is not the
        // conjugate whenever the delay is fractional.
        let folded = far_field_steering_vector(
            direction,
            &centered,
            (512 - bin) as f64 * 48_000.0 / 512.0,
            343.2,
        );
        let folded_error: f64 = positive
            .iter()
            .zip(&folded)
            .map(|(p, f)| (p.conj() - f).norm())
            .sum();
        assert!(
            folded_error > 1e-3,
            "bin {bin}: folded steering unexpectedly symmetric"
        );
    }
}

// ── bug 3: geometry and loading come from the request ────────────────────────

#[test]
fn geometry_from_request_renders_non_tetra_array_distortionless() {
    // 3-mic 10 cm linear array: impossible under the old fixed-tetra API.
    let linear_array: Vec<[f32; 3]> = vec![[-0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]];
    let direction = azimuth_elevation_unit(60.0, 0.0);
    let source = deterministic_noise(24_000, 11, 0.3);
    let capture = simulate_far_field_capture(&source, direction, &linear_array, 48_000);
    let (_, centroid) = centroid_relative_positions(&linear_array);
    let output = render_mvdr(request(
        capture,
        fixed_waypoint(direction, centroid),
        MvdrRenderOptions {
            mic_positions_m: Some(linear_array),
            diagonal_loading_trace_relative: Some(5e-2),
            covariance_window_s: Some(0.25),
        },
    ))
    .unwrap();
    assert_eq!(
        output.diagnostics.mic_geometry_source,
        MicGeometrySource::Request
    );
    assert_eq!(output.diagnostics.diagonal_loading_trace_relative, 5e-2);
    assert_eq!(output.diagnostics.covariance_window_frames, 47);
    let trim = 2_400;
    let residual: Vec<f32> = output
        .samples
        .iter()
        .zip(&source)
        .map(|(y, s)| y - s)
        .collect();
    let snr_db = ratio_db(
        band_power(&source, trim, 48_000, 300.0, 8_000.0),
        band_power(&residual, trim, 48_000, 300.0, 8_000.0),
    );
    assert!(
        snr_db > 25.0,
        "linear-array distortionless reconstruction only {snr_db:.1} dB"
    );
}

#[test]
fn channel_and_geometry_count_mismatch_is_rejected() {
    let trajectory = fixed_waypoint([1.0, 0.0, 0.0], [0.0; 3]);
    let error = render_mvdr(request(
        vec![vec![0.0; 1024]; 3],
        trajectory,
        Default::default(),
    ))
    .err()
    .expect("3 channels against the 4-mic default must fail");
    assert!(matches!(error, MvdrRenderError::InvalidRequest(_)));
}

#[test]
fn trace_relative_loading_is_level_invariant_and_tends_to_delay_and_sum() {
    let centered = centroid_relative_positions(&SIRITH_MIC_POSITIONS_M).0;
    let steering = far_field_steering_vector([0.0, 0.0, 1.0], &centered, 2_500.0, 343.2);
    let interferer = far_field_steering_vector([1.0, 0.0, 0.0], &centered, 2_500.0, 343.2);
    let mut covariance = SpatialCovarianceMatrix::zeros(4);
    covariance.accumulate_outer_product(&interferer, 1.0);
    covariance.accumulate_outer_product(&steering, 0.5);
    let weights_at = |scale: f64, loading: f64| {
        let (loaded, floor) =
            diagonally_loaded_covariance(&covariance.scaled(scale), loading, 1e-12);
        assert!(!floor);
        mvdr_weights(&loaded, &steering).unwrap()
    };
    let quiet = weights_at(1e-6, 1e-2);
    let loud = weights_at(1e3, 1e-2);
    for (q, l) in quiet.iter().zip(&loud) {
        assert!((q - l).norm() < 1e-9);
    }
    let heavily_loaded = weights_at(1.0, 1e9);
    for (w, d) in heavily_loaded.iter().zip(&steering) {
        assert!((w - d / 4.0).norm() < 1e-6);
    }
}

#[path = "render_mvdr_two_source_tests.rs"]
mod render_mvdr_two_source_tests;
