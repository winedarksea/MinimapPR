//! Static late room response of one emission into one receiver channel:
//! FFT-convolve the (air-absorption filtered) emission with the planned
//! static IR, then read the result at the receiver's own sample clock with
//! the renderer's fractional-delay kernel, so clock offset and drift apply
//! exactly as on the moving paths. The IR already holds every delay, so no
//! retarded-time solve is needed (geometry is frozen at mid-emission).

use std::sync::Mutex;

use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;

use super::propagation::{PropagationSettings, ReceiverGeometry};
use crate::world::room_render_planning::StaticRoomResponse;
use crate::world::PlannedEmission;

/// Thread-safe FFT plan cache for the static-response convolutions.
pub struct StaticRoomResponseConvolver {
    planner: Mutex<FftPlanner<f32>>,
}

impl Default for StaticRoomResponseConvolver {
    fn default() -> Self {
        Self {
            planner: Mutex::new(FftPlanner::new()),
        }
    }
}

impl StaticRoomResponseConvolver {
    /// Linear convolution of `signal` with `impulse_response`, preceded by
    /// `leading_zeros` zeros (kernel headroom so edge taps are not lost).
    fn convolve(&self, signal: &[f32], impulse_response: &[f32], leading_zeros: usize) -> Vec<f32> {
        let output_length = leading_zeros + signal.len() + impulse_response.len() - 1;
        let fft_length = output_length.next_power_of_two();
        let (forward, inverse) = {
            let mut planner = self.planner.lock().expect("fft planner poisoned");
            (
                planner.plan_fft_forward(fft_length),
                planner.plan_fft_inverse(fft_length),
            )
        };
        let spectrum_of = |samples: &[f32], offset: usize| {
            let mut buffer = vec![Complex32::new(0.0, 0.0); fft_length];
            for (slot, &value) in buffer[offset..].iter_mut().zip(samples) {
                *slot = Complex32::new(value, 0.0);
            }
            forward.process(&mut buffer);
            buffer
        };
        let mut product = spectrum_of(signal, leading_zeros);
        let response_spectrum = spectrum_of(impulse_response, 0);
        for (value, response) in product.iter_mut().zip(&response_spectrum) {
            *value *= response;
        }
        inverse.process(&mut product);
        let normalization = 1.0 / fft_length as f32;
        product[..output_length]
            .iter()
            .map(|value| value.re * normalization)
            .collect()
    }
}

/// Add `emission` through `response` into `output`. `filtered` is the
/// emission after `response.air_absorption_path_length_m` of air, with
/// emission sample 0 at index `filtered_offset`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_static_room_response(
    output: &mut [f32],
    filtered: &[f32],
    filtered_offset: usize,
    emission: &PlannedEmission,
    response: &StaticRoomResponse,
    receiver: &ReceiverGeometry,
    output_gain: f64,
    settings: &PropagationSettings,
    convolver: &StaticRoomResponseConvolver,
) {
    if response.samples.is_empty() {
        return;
    }
    let fs = settings.sample_rate_hz;
    let half_width = settings.kernel.half_width_taps();
    let leading_zeros = half_width + 1;
    // `filtered` is power-of-two padded; keep the emission and its guard
    // bands (zero-phase absorption ringing) but not the extra padding.
    let used_length = (2 * filtered_offset + emission.samples_pa_at_1m.len()).min(filtered.len());
    let convolved = convolver.convolve(&filtered[..used_length], &response.samples, leading_zeros);
    // True time of convolved[0]: filtered[filtered_offset] leaves at start_time_s.
    let first_sample_time_s = emission.start_time_s - (filtered_offset + leading_zeros) as f64 / fs;
    let last_sample_time_s = first_sample_time_s + convolved.len() as f64 / fs;
    let first = receiver
        .clock
        .sample_of_true_time(first_sample_time_s, fs)
        .floor()
        .max(0.0) as usize;
    let last = receiver
        .clock
        .sample_of_true_time(last_sample_time_s, fs)
        .ceil()
        .clamp(0.0, receiver.sample_count as f64) as usize;
    let gain = output_gain as f32;
    for (sample_index, slot) in output.iter_mut().enumerate().take(last).skip(first) {
        let reception_time_s = receiver.clock.true_time_of_sample(sample_index as f64, fs);
        let position = (reception_time_s - first_sample_time_s) * fs;
        *slot += gain * settings.kernel.evaluate(&convolved, position);
    }
}
