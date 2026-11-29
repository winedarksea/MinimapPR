/// Offline MVDR beamformer for one node's mic array (tetra default, any geometry).
/// Accepts a trajectory of `(sample_offset, [x,y,z])` waypoints in the same
/// node-local frame as the mic positions. Processing is an STFT (Hann, 50 %
/// overlap, weighted overlap-add) where, per frame and per positive bin:
/// - R is the spatial covariance averaged over a sliding window of frames
///   centred on the current frame (`covariance_window_s`), so interferers that
///   are active anywhere in the window get nulled;
/// - R is diagonally loaded by `diagonal_loading_trace_relative * tr(R) / M`;
/// - w = R^-1 d / (d^H R^-1 d) with d the far-field steering vector toward the
///   (slew-limited) trajectory direction at the bin's signed frequency;
/// - the negative-frequency half is the conjugate mirror, so output is real.
///
/// Track handoff: linear fade-in / fade-out of `fade_samples` (default 100 ms).
use std::collections::VecDeque;
use std::fmt;

use num_complex::{Complex32, Complex64};
use rustfft::{FftDirection, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::dsp_worker::SIRITH_MIC_POSITIONS_M;
use minimappr_core::dsp_math::hann_window;

#[path = "render_mvdr_weights.rs"]
mod render_mvdr_weights;
use render_mvdr_weights::{
    apply_beam_weights, centroid_relative_positions, diagonally_loaded_covariance,
    far_field_steering_vector, mvdr_weights, signed_bin_frequency_hz, SlidingBinCovarianceSum,
};

#[cfg(test)]
#[path = "render_mvdr_tests.rs"]
mod render_mvdr_tests;

// ── configuration ────────────────────────────────────────────────────────────

/// Operational constants of the renderer. Request-level overrides live in
/// `MvdrRenderOptions`; these are the documented defaults behind them.
#[derive(Clone, Copy, Debug)]
pub struct MvdrRenderConfig {
    /// STFT frame length (samples); hop is half of it.
    pub stft_frame_samples: usize,
    pub speed_of_sound_mps: f64,
    /// Default trace-relative loading. The covariance always contains the
    /// target (no target-silent masking here), so the default sits at the
    /// leak-robust end (Wave 0 probe C: 1e-3 cancels a leaking target under
    /// steering mismatch; 1e-2..1e-1 does not).
    pub default_diagonal_loading_trace_relative: f64,
    /// Absolute loading floor; only reached for (near-)silent bins.
    pub absolute_loading_floor: f64,
    /// Default sliding covariance window length (seconds).
    pub default_covariance_window_s: f64,
    /// First-order steering slew-limiter cutoff and the clamp on its alpha.
    pub steering_slew_cutoff_hz: f64,
    pub steering_slew_alpha_min: f64,
    pub steering_slew_alpha_max: f64,
    /// Default fade-in / fade-out duration (seconds).
    pub default_fade_s: f64,
}

pub const MVDR_RENDER_CONFIG: MvdrRenderConfig = MvdrRenderConfig {
    stft_frame_samples: 512,
    speed_of_sound_mps: minimappr_core::dsp_math::SPEED_OF_SOUND_MPS_F64,
    default_diagonal_loading_trace_relative: 1e-2,
    absolute_loading_floor: 1e-12,
    default_covariance_window_s: 0.5,
    steering_slew_cutoff_hz: 0.5,
    steering_slew_alpha_min: 0.01,
    steering_slew_alpha_max: 0.5,
    default_fade_s: 0.1,
};

// ── public API types ─────────────────────────────────────────────────────────

/// A single trajectory waypoint: (sample offset from recording start, xyz in
/// the node-local frame of the mic positions).
#[derive(Clone, Debug)]
pub struct TrajectoryWaypoint {
    pub sample_offset: usize,
    pub position_m: [f32; 3],
}

/// Optional per-request overrides. All `None` reproduces the legacy wire
/// contract (4-channel Sirith tetra) with the `MVDR_RENDER_CONFIG` defaults.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct MvdrRenderOptions {
    /// Node-local mic positions (metres), one per channel, channel order.
    /// Default: `SIRITH_MIC_POSITIONS_M` (requires exactly 4 channels).
    pub mic_positions_m: Option<Vec<[f32; 3]>>,
    /// Diagonal loading as a fraction of tr(R)/M. Default 1e-2.
    pub diagonal_loading_trace_relative: Option<f64>,
    /// Sliding covariance window (seconds). Default 0.5 s.
    pub covariance_window_s: Option<f64>,
}

/// Input to the MVDR render.
pub struct MvdrRenderRequest {
    /// M channels of PCM (float32, ±1.0), all the same length.
    pub channels: Vec<Vec<f32>>,
    pub sample_rate_hz: u32,
    /// Ordered trajectory waypoints covering the signal window.
    pub trajectory: Vec<TrajectoryWaypoint>,
    /// Fade duration in samples. Defaults to `default_fade_s`.
    pub fade_samples: Option<usize>,
    pub options: MvdrRenderOptions,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MicGeometrySource {
    Request,
    SirithTetraDefault,
}

/// What the render actually used, so callers can tell a defaulted geometry
/// or a floor-loaded (silent) region from a normal render.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MvdrRenderDiagnostics {
    pub mic_geometry_source: MicGeometrySource,
    pub diagonal_loading_trace_relative: f64,
    pub covariance_window_frames: usize,
    pub frames_rendered: usize,
    /// Bins where tr(R) was so small the absolute floor set the loading.
    pub bins_on_absolute_loading_floor: usize,
}

/// Mono output, same length as the input channels.
pub struct MvdrRenderOutput {
    pub samples: Vec<f32>,
    pub sample_rate_hz: u32,
    pub diagnostics: MvdrRenderDiagnostics,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MvdrRenderError {
    InvalidRequest(String),
    /// Loaded covariance was not positive definite (non-finite input).
    NumericalFailure {
        frame: usize,
        bin: usize,
    },
}

impl fmt::Display for MvdrRenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(reason) => write!(f, "invalid MVDR request: {reason}"),
            Self::NumericalFailure { frame, bin } => write!(
                f,
                "MVDR covariance not positive definite at frame {frame}, bin {bin} (non-finite input?)"
            ),
        }
    }
}

// ── entry point ──────────────────────────────────────────────────────────────

pub fn render_mvdr(request: MvdrRenderRequest) -> Result<MvdrRenderOutput, MvdrRenderError> {
    render_mvdr_with_config(request, &MVDR_RENDER_CONFIG)
}

pub fn render_mvdr_with_config(
    request: MvdrRenderRequest,
    config: &MvdrRenderConfig,
) -> Result<MvdrRenderOutput, MvdrRenderError> {
    let plan = MvdrRenderPlan::validate(&request, config)?;
    let (samples, frames_rendered, bins_on_absolute_loading_floor) =
        render_stft_mvdr(&plan, &request.channels, None, &request.trajectory)?;
    Ok(MvdrRenderOutput {
        samples,
        sample_rate_hz: request.sample_rate_hz,
        diagnostics: MvdrRenderDiagnostics {
            mic_geometry_source: plan.mic_geometry_source,
            diagonal_loading_trace_relative: plan.diagonal_loading_trace_relative,
            covariance_window_frames: plan.covariance_window_frames,
            frames_rendered,
            bins_on_absolute_loading_floor,
        },
    })
}

// ── validated render plan ────────────────────────────────────────────────────

pub(crate) struct MvdrRenderPlan {
    config: MvdrRenderConfig,
    sample_rate_hz: f64,
    mic_positions_m: Vec<[f32; 3]>,
    mic_geometry_source: MicGeometrySource,
    diagonal_loading_trace_relative: f64,
    covariance_window_frames: usize,
    fade_samples: usize,
}

impl MvdrRenderPlan {
    pub(crate) fn validate(
        request: &MvdrRenderRequest,
        config: &MvdrRenderConfig,
    ) -> Result<Self, MvdrRenderError> {
        let invalid = |reason: String| Err(MvdrRenderError::InvalidRequest(reason));
        let channel_count = request.channels.len();
        if channel_count == 0 {
            return invalid("no channels".into());
        }
        let n_samples = request.channels[0].len();
        if request.channels.iter().any(|ch| ch.len() != n_samples) {
            return invalid("all channels must have equal length".into());
        }
        if request.sample_rate_hz == 0 {
            return invalid("sample_rate_hz must be > 0".into());
        }
        let (mic_positions_m, mic_geometry_source) = match &request.options.mic_positions_m {
            Some(positions) => (positions.clone(), MicGeometrySource::Request),
            None => (
                SIRITH_MIC_POSITIONS_M.to_vec(),
                MicGeometrySource::SirithTetraDefault,
            ),
        };
        if mic_positions_m.len() != channel_count {
            return invalid(format!(
                "{channel_count} channels but {} mic positions ({mic_geometry_source:?})",
                mic_positions_m.len()
            ));
        }
        if mic_positions_m.iter().flatten().any(|v| !v.is_finite()) {
            return invalid("mic_positions_m must be finite".into());
        }
        let diagonal_loading_trace_relative = request
            .options
            .diagonal_loading_trace_relative
            .unwrap_or(config.default_diagonal_loading_trace_relative);
        if !(diagonal_loading_trace_relative > 0.0 && diagonal_loading_trace_relative.is_finite()) {
            return invalid("diagonal_loading_trace_relative must be finite and > 0".into());
        }
        let covariance_window_s = request
            .options
            .covariance_window_s
            .unwrap_or(config.default_covariance_window_s);
        if !(covariance_window_s > 0.0 && covariance_window_s.is_finite()) {
            return invalid("covariance_window_s must be finite and > 0".into());
        }
        if n_samples > 0 && request.trajectory.is_empty() {
            return invalid("trajectory must contain at least one waypoint".into());
        }
        let sample_rate_hz = request.sample_rate_hz as f64;
        let hop = (config.stft_frame_samples / 2) as f64;
        let covariance_window_frames =
            ((covariance_window_s * sample_rate_hz / hop).round() as usize).max(1);
        let fade_samples = request
            .fade_samples
            .unwrap_or((config.default_fade_s * sample_rate_hz) as usize)
            .max(1);
        Ok(Self {
            config: *config,
            sample_rate_hz,
            mic_positions_m,
            mic_geometry_source,
            diagonal_loading_trace_relative,
            covariance_window_frames,
            fade_samples,
        })
    }
}

// ── trajectory helpers ───────────────────────────────────────────────────────

fn unit_direction(v: [f64; 3]) -> Option<[f64; 3]> {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (length > 1e-9 && length.is_finite()).then(|| [v[0] / length, v[1] / length, v[2] / length])
}

/// Direction from the array centroid toward the trajectory position at
/// `sample`, linearly interpolated between bracketing waypoints. A position
/// sitting on the centroid has no direction (None); the caller keeps steering
/// where it was.
fn waypoint_direction_at(
    trajectory: &[TrajectoryWaypoint],
    sample: usize,
    centroid: [f64; 3],
) -> Option<[f64; 3]> {
    let relative = |p: [f32; 3]| {
        [
            p[0] as f64 - centroid[0],
            p[1] as f64 - centroid[1],
            p[2] as f64 - centroid[2],
        ]
    };
    let first = trajectory.first()?;
    let last = trajectory.last()?;
    if trajectory.len() == 1 || sample <= first.sample_offset {
        return unit_direction(relative(first.position_m));
    }
    if sample >= last.sample_offset {
        return unit_direction(relative(last.position_m));
    }
    let idx = trajectory.partition_point(|wp| wp.sample_offset <= sample);
    let (prev, next) = (&trajectory[idx - 1], &trajectory[idx]);
    let span = (next.sample_offset - prev.sample_offset).max(1) as f64;
    let t = (sample - prev.sample_offset) as f64 / span;
    let (p, n) = (relative(prev.position_m), relative(next.position_m));
    unit_direction([
        p[0] + t * (n[0] - p[0]),
        p[1] + t * (n[1] - p[1]),
        p[2] + t * (n[2] - p[2]),
    ])
}

fn slew_toward(current: [f64; 3], target: [f64; 3], alpha: f64) -> [f64; 3] {
    let blended = [
        (1.0 - alpha) * current[0] + alpha * target[0],
        (1.0 - alpha) * current[1] + alpha * target[1],
        (1.0 - alpha) * current[2] + alpha * target[2],
    ];
    // An exact reversal blends to zero; snap to the target in that case.
    unit_direction(blended).unwrap_or(target)
}

// ── STFT MVDR core ───────────────────────────────────────────────────────────

/// Windowed spectrum of one frame, positive bins only, laid out [bin * M + ch].
fn positive_bin_frame_spectrum(
    channels: &[Vec<f32>],
    frame_start: usize,
    window: &[f32],
    fft: &dyn rustfft::Fft<f32>,
) -> Vec<Complex64> {
    let frame_len = window.len();
    let positive_bins = frame_len / 2 + 1;
    let channel_count = channels.len();
    let mut spectrum = vec![Complex64::new(0.0, 0.0); positive_bins * channel_count];
    let mut buffer = vec![Complex32::new(0.0, 0.0); frame_len];
    for (ch, samples) in channels.iter().enumerate() {
        for (i, slot) in buffer.iter_mut().enumerate() {
            let sample = samples.get(frame_start + i).copied().unwrap_or(0.0);
            *slot = Complex32::new(sample * window[i], 0.0);
        }
        fft.process(&mut buffer);
        for bin in 0..positive_bins {
            let value = buffer[bin];
            spectrum[bin * channel_count + ch] = Complex64::new(value.re as f64, value.im as f64);
        }
    }
    spectrum
}

/// Core renderer. Weights come from the covariance of `covariance_channels`;
/// they are applied to `render_channels` when given (tests use this to push
/// target-only / interferer-only signals through mixture-derived weights),
/// otherwise to `covariance_channels`. Returns (samples, frames, floor bins).
pub(crate) fn render_stft_mvdr(
    plan: &MvdrRenderPlan,
    covariance_channels: &[Vec<f32>],
    render_channels: Option<&[Vec<f32>]>,
    trajectory: &[TrajectoryWaypoint],
) -> Result<(Vec<f32>, usize, usize), MvdrRenderError> {
    let n_samples = covariance_channels[0].len();
    if n_samples == 0 {
        return Ok((Vec::new(), 0, 0));
    }
    let config = &plan.config;
    let frame_len = config.stft_frame_samples;
    let hop = frame_len / 2;
    let positive_bins = frame_len / 2 + 1;
    let channel_count = covariance_channels.len();
    let window = hann_window(frame_len);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft(frame_len, FftDirection::Forward);
    let ifft = planner.plan_fft(frame_len, FftDirection::Inverse);
    let (centered_positions, centroid) = centroid_relative_positions(&plan.mic_positions_m);

    let half_window = plan.covariance_window_frames / 2;
    let frame_count = n_samples.div_ceil(hop);
    let mut covariance_sums = vec![SlidingBinCovarianceSum::zeros(channel_count); positive_bins];
    let mut frames_in_window: VecDeque<(usize, Vec<Complex64>)> = VecDeque::new();
    let mut next_frame_to_add = 0usize;

    let slew_alpha = (1.0
        - (-2.0 * std::f64::consts::PI * config.steering_slew_cutoff_hz * hop as f64
            / plan.sample_rate_hz)
            .exp())
    .clamp(
        config.steering_slew_alpha_min,
        config.steering_slew_alpha_max,
    );
    let mut current_direction = trajectory
        .iter()
        .find_map(|wp| waypoint_direction_at(std::slice::from_ref(wp), 0, centroid))
        .ok_or_else(|| {
            MvdrRenderError::InvalidRequest("every waypoint sits on the array centroid".into())
        })?;

    let mut output = vec![0.0f32; n_samples];
    let mut window_energy = vec![0.0f32; n_samples];
    let mut bins_on_absolute_loading_floor = 0usize;
    let mut full_spectrum = vec![Complex32::new(0.0, 0.0); frame_len];
    let bin_slice = |bin: usize| bin * channel_count..(bin + 1) * channel_count;

    for frame in 0..frame_count {
        let frame_start = frame * hop;
        // Slide the covariance window to [frame - half, frame + half].
        while next_frame_to_add < frame_count && next_frame_to_add <= frame + half_window {
            let spectrum = positive_bin_frame_spectrum(
                covariance_channels,
                next_frame_to_add * hop,
                &window,
                fft.as_ref(),
            );
            for (bin, sum) in covariance_sums.iter_mut().enumerate() {
                sum.add_frame(&spectrum[bin_slice(bin)]);
            }
            frames_in_window.push_back((next_frame_to_add, spectrum));
            next_frame_to_add += 1;
        }
        while frames_in_window
            .front()
            .is_some_and(|(index, _)| index + half_window < frame)
        {
            let (_, spectrum) = frames_in_window.pop_front().expect("front checked");
            for (bin, sum) in covariance_sums.iter_mut().enumerate() {
                sum.remove_frame(&spectrum[bin_slice(bin)]);
            }
        }
        let frames_averaged = frames_in_window.len() as f64;

        if let Some(target) = waypoint_direction_at(trajectory, frame_start + hop / 2, centroid) {
            current_direction = slew_toward(current_direction, target, slew_alpha);
        }

        let owned_render_spectrum;
        let render_spectrum: &[Complex64] = match render_channels {
            Some(channels) => {
                owned_render_spectrum =
                    positive_bin_frame_spectrum(channels, frame_start, &window, fft.as_ref());
                &owned_render_spectrum
            }
            None => {
                let offset = frame - frames_in_window.front().expect("window holds frame").0;
                &frames_in_window[offset].1
            }
        };

        for bin in 0..positive_bins {
            let covariance = covariance_sums[bin].sum.scaled(1.0 / frames_averaged);
            let (loaded, floor_applied) = diagonally_loaded_covariance(
                &covariance,
                plan.diagonal_loading_trace_relative,
                config.absolute_loading_floor,
            );
            bins_on_absolute_loading_floor += floor_applied as usize;
            let frequency_hz = signed_bin_frequency_hz(bin, frame_len, plan.sample_rate_hz);
            let steering = far_field_steering_vector(
                current_direction,
                &centered_positions,
                frequency_hz,
                config.speed_of_sound_mps,
            );
            let weights = mvdr_weights(&loaded, &steering)
                .ok_or(MvdrRenderError::NumericalFailure { frame, bin })?;
            let beam = apply_beam_weights(&weights, &render_spectrum[bin_slice(bin)]);
            let beam32 = Complex32::new(beam.re as f32, beam.im as f32);
            if bin == 0 || bin == frame_len / 2 {
                // DC and Nyquist are their own mirror: real for a real signal.
                full_spectrum[bin] = Complex32::new(beam32.re, 0.0);
            } else {
                full_spectrum[bin] = beam32;
                full_spectrum[frame_len - bin] = beam32.conj();
            }
        }

        ifft.process(&mut full_spectrum);
        let inverse_scale = 1.0 / frame_len as f32;
        let samples_in_frame = (n_samples - frame_start).min(frame_len);
        for i in 0..samples_in_frame {
            output[frame_start + i] += full_spectrum[i].re * inverse_scale * window[i];
            window_energy[frame_start + i] += window[i] * window[i];
        }
    }

    for (sample, energy) in output.iter_mut().zip(&window_energy) {
        if *energy > 1e-6 {
            *sample /= energy;
        }
    }
    apply_track_fades(&mut output, plan.fade_samples);
    Ok((output, frame_count, bins_on_absolute_loading_floor))
}

/// Linear fade-in from silence and fade-out to silence at the render edges.
fn apply_track_fades(samples: &mut [f32], fade_samples: usize) {
    let total = samples.len();
    for (i, sample) in samples.iter_mut().enumerate() {
        if i < fade_samples {
            *sample *= i as f32 / fade_samples as f32;
        }
        let remaining = total - i;
        if remaining < fade_samples {
            *sample *= remaining as f32 / fade_samples as f32;
        }
    }
}
