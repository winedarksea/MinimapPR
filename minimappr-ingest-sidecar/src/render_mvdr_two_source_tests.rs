//! Two far-field sources on the 5 cm Sirith tetra: interferer null and
//! distortionless target, on the ensemble covariance and end to end.

use super::super::render_mvdr_weights::*;
use super::super::*;
use super::*;

const ACCEPTANCE_BANDS_HZ: [(f64, f64); 4] = [
    (2_000.0, 3_000.0),
    (3_000.0, 4_000.0),
    (4_000.0, 6_000.0),
    (6_000.0, 8_000.0),
];

struct TwoSourceMeasurement {
    /// (low_hz, high_hz, interferer null dB, target gain dB) per band.
    bands: Vec<(f64, f64, f64, f64)>,
    /// Full mixture render vs clean target source, 2-8 kHz.
    mixture_to_target_db: f64,
}

/// Target az 20 el 10, interferer az 110 el 5 (equal power), -60 dB sensor
/// noise, 1 s at 48 kHz on the 5 cm tetra. Weights are estimated from the
/// mixture and applied separately to the target-only and interferer-only
/// captures, so null depth and distortion are measured exactly.
fn measure_two_source_tetra(
    duration_s: usize,
    options: MvdrRenderOptions,
    config: &MvdrRenderConfig,
) -> TwoSourceMeasurement {
    let sample_rate = ACCEPTANCE_SAMPLE_RATE_HZ;
    let length = sample_rate as usize * duration_s;
    let geometry = SIRITH_MIC_POSITIONS_M.to_vec();
    let target_direction = azimuth_elevation_unit(20.0, 10.0);
    let interferer_direction = azimuth_elevation_unit(110.0, 5.0);
    let target_source = deterministic_noise(length, 101, 0.3);
    let interferer_source = deterministic_noise(length, 202, 0.3);
    let target =
        simulate_far_field_capture(&target_source, target_direction, &geometry, sample_rate);
    let interferer = simulate_far_field_capture(
        &interferer_source,
        interferer_direction,
        &geometry,
        sample_rate,
    );
    let sensor_noise: Vec<Vec<f32>> = (0..4)
        .map(|ch| deterministic_noise(length, 303 + ch, 3e-4))
        .collect();
    let mixture = add_channels(&add_channels(&target, &interferer), &sensor_noise);

    let (_, centroid) = centroid_relative_positions(&geometry);
    let render_request = request(
        mixture.clone(),
        fixed_waypoint(target_direction, centroid),
        options,
    );
    let plan = MvdrRenderPlan::validate(&render_request, config).unwrap();
    let trajectory = &render_request.trajectory;
    let render = |channels: &[Vec<f32>]| {
        render_stft_mvdr(&plan, &mixture, Some(channels), trajectory)
            .unwrap()
            .0
    };
    let target_output = render(&target);
    let interferer_output = render(&interferer);

    let trim = (sample_rate / 10) as usize;
    let bands = ACCEPTANCE_BANDS_HZ
        .iter()
        .map(|&(low, high)| {
            let null_db = ratio_db(
                band_power(&interferer_source, trim, sample_rate, low, high),
                band_power(&interferer_output, trim, sample_rate, low, high),
            );
            let target_gain_db = ratio_db(
                band_power(&target_output, trim, sample_rate, low, high),
                band_power(&target_source, trim, sample_rate, low, high),
            );
            (low, high, null_db, target_gain_db)
        })
        .collect();
    // The public path on the mixture must agree with the linear split.
    let full = render_mvdr_with_config(render_request, config)
        .unwrap()
        .samples;
    let target_residual: Vec<f32> = full
        .iter()
        .zip(&target_source)
        .map(|(y, s)| y - s)
        .collect();
    let mixture_to_target_db = ratio_db(
        band_power(&target_source, trim, sample_rate, 2_000.0, 8_000.0),
        band_power(&target_residual, trim, sample_rate, 2_000.0, 8_000.0),
    );
    TwoSourceMeasurement {
        bands,
        mixture_to_target_db,
    }
}

fn summarise(label: &str, measurement: &TwoSourceMeasurement) {
    let bands: Vec<String> = measurement
        .bands
        .iter()
        .map(|(low, high, null_db, gain_db)| {
            format!("{low}-{high} Hz null {null_db:.1} dB gain {gain_db:+.3} dB")
        })
        .collect();
    println!(
        "{label}: {}; mixture vs target {:.1} dB",
        bands.join("; "),
        measurement.mixture_to_target_db
    );
}

/// Acceptance: with the ensemble covariance R = d_t d_t^H + d_i d_i^H + 1e-6 I
/// (target AND interferer in R, equal power) at every 512-point bin from 2 to
/// 8 kHz, the repaired weights at the default loading null the interferer by
/// >= 30 dB and pass the target with unit (0 dB) response.
#[test]
fn two_source_tetra_ensemble_covariance_nulls_interferer_distortionless() {
    let config = MVDR_RENDER_CONFIG;
    let centered = centroid_relative_positions(&SIRITH_MIC_POSITIONS_M).0;
    let target_direction = azimuth_elevation_unit(20.0, 10.0);
    let interferer_direction = azimuth_elevation_unit(110.0, 5.0);
    let sensor_noise_power = 1e-6;
    let mut summary = Vec::new();
    for &(low, high) in &ACCEPTANCE_BANDS_HZ {
        let mut worst_null_db = f64::INFINITY;
        let mut worst_target_error_db: f64 = 0.0;
        for bin in 0..=config.stft_frame_samples / 2 {
            let frequency = signed_bin_frequency_hz(
                bin,
                config.stft_frame_samples,
                ACCEPTANCE_SAMPLE_RATE_HZ as f64,
            );
            if frequency < low || frequency >= high {
                continue;
            }
            let steer = |direction| {
                far_field_steering_vector(
                    direction,
                    &centered,
                    frequency,
                    config.speed_of_sound_mps,
                )
            };
            let (target, interferer) = (steer(target_direction), steer(interferer_direction));
            let mut covariance = SpatialCovarianceMatrix::zeros(4);
            covariance.accumulate_outer_product(&target, 1.0);
            covariance.accumulate_outer_product(&interferer, 1.0);
            for i in 0..4 {
                covariance.entries[i * 4 + i] += Complex64::new(sensor_noise_power, 0.0);
            }
            let (loaded, _) = diagonally_loaded_covariance(
                &covariance,
                config.default_diagonal_loading_trace_relative,
                config.absolute_loading_floor,
            );
            let weights = mvdr_weights(&loaded, &target).unwrap();
            let target_response = apply_beam_weights(&weights, &target);
            let interferer_response = apply_beam_weights(&weights, &interferer);
            assert!((target_response - Complex64::new(1.0, 0.0)).norm() < 1e-9);
            worst_target_error_db =
                worst_target_error_db.max((20.0 * target_response.norm().log10()).abs());
            worst_null_db = worst_null_db.min(-20.0 * interferer_response.norm().log10());
        }
        summary.push(format!(
            "{low}-{high} Hz worst null {worst_null_db:.1} dB, target {worst_target_error_db:.2e} dB"
        ));
        assert!(
            worst_null_db >= 30.0,
            "{low}-{high} Hz null {worst_null_db:.1} dB < 30 dB"
        );
    }
    println!("ensemble two-source tetra MVDR: {}", summary.join("; "));
}

/// End-to-end render on simulated captures. The covariance is estimated from
/// the mixture, so MVDR spends interferer leakage cancelling the target's
/// finite-sample correlation with it: null depth is snapshot-limited, about
/// 10 log10(effective frames), +3 dB per doubling of `covariance_window_s`
/// (measured 2026-11-29 at 48 kHz: 0.5 s -> 19.8-21.0 dB, 4 s -> 25.5-29.1 dB).
/// Gates sit just under the measured values; distortionless stays tight.
#[test]
fn two_source_tetra_render_null_is_snapshot_limited_and_distortionless() {
    let short_window = measure_two_source_tetra(1, Default::default(), &MVDR_RENDER_CONFIG);
    let long_window = measure_two_source_tetra(
        2,
        MvdrRenderOptions {
            covariance_window_s: Some(2.0),
            ..Default::default()
        },
        &MVDR_RENDER_CONFIG,
    );
    summarise("render 1 s signal, default 0.5 s window", &short_window);
    summarise("render 2 s signal, 2 s window", &long_window);
    for (short, long) in short_window.bands.iter().zip(&long_window.bands) {
        let (low, high, short_null, short_gain) = *short;
        let (_, _, long_null, long_gain) = *long;
        assert!(
            short_null >= 17.0,
            "{low}-{high} Hz default-window null {short_null:.1} dB"
        );
        assert!(
            long_null >= short_null + 1.5,
            "{low}-{high} Hz: longer window did not deepen the null"
        );
        assert!(
            short_gain.abs() <= 0.1 && long_gain.abs() <= 0.1,
            "{low}-{high} Hz target gain"
        );
    }
    assert!(short_window.mixture_to_target_db >= 17.0);
}
