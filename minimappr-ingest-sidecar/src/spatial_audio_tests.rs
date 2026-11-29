//! Tests for the first-order AmbiX encoder: shape, ACN reorder and the
//! signed-direction acceptance gate (plane waves rendered onto the Sirith
//! tetra, A-to-B, intensity-vector bearing within 5 deg).

use super::*;

const SIRITH_MIC_POSITIONS_M: [[f64; 3]; 4] = [
    [0.0, 0.050, 0.0],
    [0.0433, 0.025, 0.0],
    [0.0, 0.0, 0.0],
    [0.02165, 0.025, 0.04082],
];
const DIRECTION_TEST_SAMPLE_RATE_HZ: u32 = 16_000;
const DIRECTION_TEST_SAMPLES: usize = 8192;
const DIRECTION_TEST_BAND_HZ: (f64, f64) = (150.0, 6000.0);
const MAX_SIGNED_AZIMUTH_ERROR_DEG: f64 = 5.0;
const MAX_ELEVATION_ERROR_DEG: f64 = 5.0;

/// Deterministic band-limited spectrum (xorshift noise, no RNG crate needed).
fn band_limited_spectrum(sample_rate_hz: u32, n: usize) -> Vec<Complex64> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut buffer: Vec<Complex64> = (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            Complex64::new((state as f64 / u64::MAX as f64) - 0.5, 0.0)
        })
        .collect();
    FftPlanner::<f64>::new()
        .plan_fft(n, FftDirection::Forward)
        .process(&mut buffer);
    for (bin, value) in buffer.iter_mut().enumerate() {
        let folded_bin = bin.min(n - bin);
        let freq_hz = folded_bin as f64 * sample_rate_hz as f64 / n as f64;
        if freq_hz < DIRECTION_TEST_BAND_HZ.0 || freq_hz > DIRECTION_TEST_BAND_HZ.1 {
            *value = Complex64::new(0.0, 0.0);
        }
    }
    buffer
}

/// Exact (circular, FFT-domain) plane wave from listener-frame azimuth/elevation.
fn render_plane_wave(azimuth_deg: f64, elevation_deg: f64) -> Vec<Vec<f32>> {
    let n = DIRECTION_TEST_SAMPLES;
    let sample_rate_hz = DIRECTION_TEST_SAMPLE_RATE_HZ;
    let spectrum = band_limited_spectrum(sample_rate_hz, n);
    let (az, el) = (azimuth_deg.to_radians(), elevation_deg.to_radians());
    let direction = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
    let positions = centroid_corrected_positions(&SIRITH_MIC_POSITIONS_M);
    let ifft = FftPlanner::<f64>::new().plan_fft(n, FftDirection::Inverse);
    positions
        .iter()
        .map(|position| {
            let advance_s = (position[0] * direction[0]
                + position[1] * direction[1]
                + position[2] * direction[2])
                / SPEED_OF_SOUND_MPS;
            let mut buffer: Vec<Complex64> = spectrum
                .iter()
                .enumerate()
                .map(|(bin, value)| {
                    let signed_bin = if bin <= n / 2 { bin as f64 } else { bin as f64 - n as f64 };
                    let freq_hz = signed_bin * sample_rate_hz as f64 / n as f64;
                    value * Complex64::from_polar(1.0, 2.0 * PI * freq_hz * advance_s)
                })
                .collect();
            ifft.process(&mut buffer);
            buffer.iter().map(|value| (value.re / n as f64 * 0.2) as f32).collect()
        })
        .collect()
}

fn intensity_bearing_deg(bformat: &[Vec<f32>]) -> (f64, f64) {
    let margin = 1024;
    let n = bformat[ACN_W].len();
    let mut intensity = [0.0f64; 3];
    for (axis, &row) in FIRST_ORDER_ACN_ROWS_FOR_XYZ.iter().enumerate() {
        intensity[axis] = (margin..n - margin)
            .map(|index| bformat[ACN_W][index] as f64 * bformat[row][index] as f64)
            .sum();
    }
    let azimuth = intensity[1].atan2(intensity[0]).to_degrees();
    let elevation = intensity[2]
        .atan2((intensity[0] * intensity[0] + intensity[1] * intensity[1]).sqrt())
        .to_degrees();
    (azimuth, elevation)
}

fn wrap_degrees(angle_deg: f64) -> f64 {
    (angle_deg + 180.0).rem_euclid(360.0) - 180.0
}

#[test]
fn model_order_rows_reorder_to_acn() {
    assert_eq!(model_order_to_acn(vec!['W', 'X', 'Y', 'Z']), vec!['W', 'Y', 'Z', 'X']);
}

#[test]
fn linear_atob_signed_bearing_within_gate_on_ring() {
    for &elevation_deg in &[-30.0, 0.0, 30.0] {
        for step in 0..8 {
            let azimuth_deg = -180.0 + 45.0 * step as f64;
            let output = atob_foa_linear(AmbisonicsRenderRequest {
                channels: render_plane_wave(azimuth_deg, elevation_deg),
                mic_positions_m: SIRITH_MIC_POSITIONS_M.to_vec(),
                sample_rate_hz: DIRECTION_TEST_SAMPLE_RATE_HZ,
                block_size: 1024,
                hop_size: 256,
            });
            let (estimated_az, estimated_el) = intensity_bearing_deg(&output.bformat);
            let azimuth_error = wrap_degrees(estimated_az - azimuth_deg);
            let elevation_error = estimated_el - elevation_deg;
            assert!(
                azimuth_error.abs() <= MAX_SIGNED_AZIMUTH_ERROR_DEG
                    && elevation_error.abs() <= MAX_ELEVATION_ERROR_DEG,
                "source az {azimuth_deg} el {elevation_deg}: estimated az {estimated_az:.2} \
                 el {estimated_el:.2} (signed az error {azimuth_error:.2})"
            );
        }
    }
}

#[test]
fn unit_plane_wave_from_front_has_sn3d_w_equal_to_x() {
    let output = atob_foa_linear(AmbisonicsRenderRequest {
        channels: render_plane_wave(0.0, 0.0),
        mic_positions_m: SIRITH_MIC_POSITIONS_M.to_vec(),
        sample_rate_hz: DIRECTION_TEST_SAMPLE_RATE_HZ,
        block_size: 1024,
        hop_size: 256,
    });
    let energy = |row: usize| -> f64 { output.bformat[row][1024..7168].iter().map(|v| (*v as f64).powi(2)).sum() };
    let x_to_w = (energy(3) / energy(ACN_W)).sqrt();
    // SN3D: |X| == |W| on axis, up to model roll-off and the alias low-pass.
    assert!(x_to_w > 0.6 && x_to_w < 1.2, "X/W ratio {x_to_w:.3}");
}

#[test]
fn linear_encoder_returns_foa_shape() {
    let n = 2048;
    let request = AmbisonicsRenderRequest {
        channels: vec![vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]],
        mic_positions_m: vec![
            [0.0, 0.050, 0.0],
            [0.0433, 0.025, 0.0],
            [0.0, 0.0, 0.0],
            [0.02165, 0.025, 0.04082],
        ],
        sample_rate_hz: 16_000,
        block_size: 1024,
        hop_size: 512,
    };
    let output = atob_foa_linear(request);
    assert_eq!(output.bformat.len(), 4);
    assert_eq!(output.bformat[0].len(), n);
    assert!(output
        .bformat
        .iter()
        .flatten()
        .all(|sample| sample.is_finite()));
}

#[test]
fn parametric_encoder_returns_foa_shape() {
    let n = 2048;
    let request = AmbisonicsRenderRequest {
        channels: vec![vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]],
        mic_positions_m: vec![
            [0.0, 0.050, 0.0],
            [0.0433, 0.025, 0.0],
            [0.0, 0.0, 0.0],
            [0.02165, 0.025, 0.04082],
        ],
        sample_rate_hz: 16_000,
        block_size: 1024,
        hop_size: 512,
    };
    let output = encode_ambisonics(
        request,
        &AmbisonicsProfile::from_name("parametric_v2").unwrap(),
    );
    assert_eq!(output.bformat.len(), 4);
    assert_eq!(output.bformat[0].len(), n);
    assert!(output
        .bformat
        .iter()
        .flatten()
        .all(|sample| sample.is_finite()));
}
