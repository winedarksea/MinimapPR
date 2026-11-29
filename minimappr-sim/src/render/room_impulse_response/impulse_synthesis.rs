//! Static impulse response for one (source, mic) pair: every image becomes a
//! band-limited fractional-delay impulse (the same Kaiser-sinc as the
//! renderer's kernel) of amplitude reflection_gain / r at delay r / c, then
//! an optional stochastic tail replaces the part the order-truncated image
//! set cannot represent.

use super::image_sources::{enumerate_image_sources_in_order_range, ImageSource};
use super::ShoeboxRoom;
use crate::physics::fractional_delay::{windowed_sinc, FractionalDelayKernelConfig};
use crate::physics::geometry::{distance, Vec3};
use crate::signals::noise::{derive_stream_rng, standard_normal_approx};

/// Amplitude decays 60 dB over RT60: exp(−3 ln10 · t / RT60).
const SIXTY_DECIBEL_AMPLITUDE_DECAY_NEPERS: f64 = 3.0 * std::f64::consts::LN_10;
/// Omitted orders searched for the earliest arrival the image set lacks:
/// the earliest image of order N+1 or N+2 bounds where truncation starts.
const OMITTED_ORDER_SEARCH_DEPTH: u32 = 2;
const LATE_TAIL_RNG_PURPOSE: &str = "room_late_reverberation_tail";

#[derive(Clone, Debug)]
pub struct RoomImpulseResponseConfig {
    pub sample_rate_hz: f64,
    pub speed_of_sound_mps: f64,
    pub length_s: f64,
    /// 1/r is clamped below this distance (mirrors `RenderConfig`).
    pub minimum_path_length_m: f64,
    pub fractional_delay: FractionalDelayKernelConfig,
    /// Images below this order are left out (0 keeps the direct path).
    /// Lets a hybrid renderer draw early orders as exact moving paths.
    pub minimum_reflection_order: u32,
    pub late_tail: Option<LateReverberationTailConfig>,
}

/// Stochastic exponential tail matched in level to the image response.
#[derive(Clone, Debug)]
pub struct LateReverberationTailConfig {
    pub rt60_s: f64,
    /// Image-response energy in this window just before the crossover sets
    /// the tail level.
    pub matching_window_s: f64,
    /// Equal-power crossfade ending at the crossover time.
    pub crossfade_s: f64,
    pub scenario_seed: u64,
    /// Keys the tail noise: per (source, mic) pair for an independent tail,
    /// per (source, device) for a device-coherent one.
    pub stream_index: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageArrival {
    pub delay_s: f64,
    pub path_length_m: f64,
    /// Amplitude relative to the 1 m source level.
    pub gain: f64,
}

/// Which late-response path was taken (no silent fallback).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LateTailOutcome {
    NotRequested,
    /// The image set is complete over the whole IR length.
    NotNeeded,
    Applied {
        crossover_s: f64,
        rt60_s: f64,
        start_amplitude: f64,
    },
}

#[derive(Clone, Debug)]
pub struct RoomImpulseResponse {
    pub samples: Vec<f32>,
    pub sample_rate_hz: f64,
    /// `None` when `minimum_reflection_order > 0`.
    pub direct_path: Option<ImageArrival>,
    pub rendered_image_count: usize,
    /// Images of allowed order whose impulse falls past the IR end.
    pub images_beyond_length: usize,
    /// Earliest arrival of an image above the max order: the response is
    /// exact (all orders) before this time.
    pub image_set_complete_until_s: f64,
    pub late_tail: LateTailOutcome,
}

/// Polyphase table of normalised Kaiser-sinc taps (sum = 1 per phase, as in
/// `FractionalDelayKernel`, so an impulse's taps sum exactly to its gain).
struct FractionalImpulseTaps {
    half_width_taps: usize,
    phase_count: usize,
    table: Vec<f64>,
}

impl FractionalImpulseTaps {
    fn new(config: FractionalDelayKernelConfig) -> Self {
        let taps_per_phase = 2 * config.half_width_taps;
        let half_width = config.half_width_taps as f64;
        let mut table = Vec::with_capacity(taps_per_phase * config.phase_count);
        for phase in 0..config.phase_count {
            let fraction = phase as f64 / config.phase_count as f64;
            let row: Vec<f64> = (0..taps_per_phase)
                .map(|k| {
                    let offset = fraction - (k as f64 - half_width + 1.0);
                    windowed_sinc(
                        offset,
                        half_width,
                        config.cutoff_fraction_of_nyquist,
                        config.kaiser_beta,
                    )
                })
                .collect();
            let sum: f64 = row.iter().sum();
            table.extend(row.iter().map(|weight| weight / sum));
        }
        Self {
            half_width_taps: config.half_width_taps,
            phase_count: config.phase_count,
            table,
        }
    }

    /// Add an impulse of `gain` at real sample `position`; false if any tap
    /// would fall outside `output`.
    fn add_impulse(&self, output: &mut [f64], position: f64, gain: f64) -> bool {
        let floor = position.floor();
        let mut base = floor as i64;
        let mut phase = ((position - floor) * self.phase_count as f64).round() as usize;
        if phase == self.phase_count {
            phase = 0;
            base += 1;
        }
        let taps = 2 * self.half_width_taps;
        let first = base - self.half_width_taps as i64 + 1;
        if first < 0 || first as usize + taps > output.len() {
            return false;
        }
        let weights = &self.table[phase * taps..(phase + 1) * taps];
        for (slot, weight) in output[first as usize..first as usize + taps]
            .iter_mut()
            .zip(weights)
        {
            *slot += gain * weight;
        }
        true
    }
}

fn arrival(
    room: &ShoeboxRoom,
    image: &ImageSource,
    source_m: Vec3,
    mic_m: Vec3,
    config: &RoomImpulseResponseConfig,
) -> ImageArrival {
    let path_length_m = distance(image.position_for(room, source_m), mic_m);
    ImageArrival {
        delay_s: path_length_m / config.speed_of_sound_mps,
        path_length_m,
        gain: image.reflection_gain / path_length_m.max(config.minimum_path_length_m),
    }
}

fn validate(
    room: &ShoeboxRoom,
    source_m: Vec3,
    mic_m: Vec3,
    config: &RoomImpulseResponseConfig,
) -> Result<(), String> {
    if !room.contains(source_m) || !room.contains(mic_m) {
        return Err(format!(
            "source {source_m:?} and mic {mic_m:?} must lie inside the room"
        ));
    }
    if !(config.sample_rate_hz > 0.0 && config.speed_of_sound_mps > 0.0 && config.length_s > 0.0) {
        return Err("sample rate, speed of sound and IR length must be positive".into());
    }
    if let Some(tail) = &config.late_tail {
        if !(tail.rt60_s.is_finite() && tail.rt60_s > 0.0) {
            return Err(format!(
                "late tail RT60 {} s must be positive and finite",
                tail.rt60_s
            ));
        }
        if !(tail.matching_window_s > 0.0 && tail.crossfade_s >= 0.0) {
            return Err(
                "late tail matching window must be positive, crossfade non-negative".into(),
            );
        }
    }
    Ok(())
}

/// Unit-variance noise that drives the late tail.
#[derive(Clone, Copy, Debug)]
pub enum LateTailNoise<'a> {
    /// Independent white noise from the tail's own `stream_index`.
    IndependentStream,
    /// Caller-supplied noise indexed by absolute IR sample (e.g. one column
    /// of `generate_diffuse_coherent_noise`, coherent across a device's mics).
    Shared(&'a [f64]),
}

/// Impulse response from `source_m` to `mic_m` using `images` (all orders
/// up to `max_reflection_order`, as from `enumerate_image_sources`), with an
/// independent late-tail noise stream.
pub fn synthesize_room_impulse_response(
    room: &ShoeboxRoom,
    images: &[ImageSource],
    max_reflection_order: u32,
    source_m: Vec3,
    mic_m: Vec3,
    config: &RoomImpulseResponseConfig,
) -> Result<RoomImpulseResponse, String> {
    synthesize_room_impulse_response_with_tail_noise(
        room,
        images,
        max_reflection_order,
        source_m,
        mic_m,
        config,
        LateTailNoise::IndependentStream,
    )
}

/// As `synthesize_room_impulse_response`, with the tail noise chosen by the caller.
pub fn synthesize_room_impulse_response_with_tail_noise(
    room: &ShoeboxRoom,
    images: &[ImageSource],
    max_reflection_order: u32,
    source_m: Vec3,
    mic_m: Vec3,
    config: &RoomImpulseResponseConfig,
    tail_noise: LateTailNoise,
) -> Result<RoomImpulseResponse, String> {
    validate(room, source_m, mic_m, config)?;
    let sample_count = (config.length_s * config.sample_rate_hz).ceil() as usize;
    if let LateTailNoise::Shared(noise) = tail_noise {
        if noise.len() < sample_count {
            return Err(format!(
                "shared late-tail noise has {} samples, IR needs {sample_count}",
                noise.len()
            ));
        }
    }
    let taps = FractionalImpulseTaps::new(config.fractional_delay);
    let mut response = vec![0.0f64; sample_count];
    // Orders below `minimum_reflection_order` are drawn elsewhere (exact
    // moving paths) but still count when matching the tail level, so the
    // tail joins the complete response, not the truncated one.
    let mut excluded_low_orders = config
        .late_tail
        .as_ref()
        .map(|_| vec![0.0f64; sample_count]);
    let (mut rendered_image_count, mut images_beyond_length) = (0, 0);
    let mut direct_path = None;
    for image in images {
        let included = image.reflection_order >= config.minimum_reflection_order;
        let target = match (&mut excluded_low_orders, included) {
            (_, true) => &mut response,
            (Some(excluded), false) => excluded,
            (None, false) => continue,
        };
        let image_arrival = arrival(room, image, source_m, mic_m, config);
        let position = image_arrival.delay_s * config.sample_rate_hz;
        let fits = taps.add_impulse(target, position, image_arrival.gain);
        if !included {
            continue;
        }
        if image.is_direct_path() {
            direct_path = Some(image_arrival);
        }
        if fits {
            rendered_image_count += 1;
        } else {
            images_beyond_length += 1;
        }
    }
    let image_set_complete_until_s = enumerate_image_sources_in_order_range(
        room,
        max_reflection_order + 1,
        max_reflection_order + OMITTED_ORDER_SEARCH_DEPTH,
    )
    .iter()
    .map(|image| arrival(room, image, source_m, mic_m, config).delay_s)
    .fold(f64::INFINITY, f64::min);

    let late_tail = match &config.late_tail {
        None => LateTailOutcome::NotRequested,
        Some(_) if image_set_complete_until_s >= config.length_s => LateTailOutcome::NotNeeded,
        Some(tail) => apply_late_tail(
            &mut response,
            excluded_low_orders.as_deref(),
            image_set_complete_until_s,
            tail,
            config.sample_rate_hz,
            tail_noise,
        )?,
    };
    Ok(RoomImpulseResponse {
        samples: response.iter().map(|&v| v as f32).collect(),
        sample_rate_hz: config.sample_rate_hz,
        direct_path,
        rendered_image_count,
        images_beyond_length,
        image_set_complete_until_s,
        late_tail,
    })
}

/// Replace the response from `crossover_s` on with decaying noise whose
/// expected energy in the matching window equals the complete image
/// response's (`response` plus any `excluded_low_orders`).
fn apply_late_tail(
    response: &mut [f64],
    excluded_low_orders: Option<&[f64]>,
    crossover_s: f64,
    tail: &LateReverberationTailConfig,
    sample_rate_hz: f64,
    tail_noise: LateTailNoise,
) -> Result<LateTailOutcome, String> {
    let crossover_sample = (crossover_s * sample_rate_hz).round() as usize;
    let window_samples = (tail.matching_window_s * sample_rate_hz).round() as usize;
    if window_samples == 0 || crossover_sample < window_samples {
        return Err(format!(
            "late tail crossover {crossover_s:.4} s is earlier than its matching window \
             {} s: raise max_reflection_order or shorten the window",
            tail.matching_window_s
        ));
    }
    let amplitude_decay_per_sample =
        SIXTY_DECIBEL_AMPLITUDE_DECAY_NEPERS / (tail.rt60_s * sample_rate_hz);
    let envelope = |sample: usize| {
        (-(sample as f64 - crossover_sample as f64) * amplitude_decay_per_sample).exp()
    };
    let window = crossover_sample - window_samples..crossover_sample;
    let image_energy: f64 = window
        .clone()
        .map(|n| {
            let complete = response[n] + excluded_low_orders.map_or(0.0, |low| low[n]);
            complete * complete
        })
        .sum();
    let unit_tail_energy: f64 = window.map(|n| envelope(n).powi(2)).sum();
    let start_amplitude = (image_energy / unit_tail_energy).sqrt();

    let crossfade_samples =
        ((tail.crossfade_s * sample_rate_hz).round() as usize).min(crossover_sample);
    let fade_start = crossover_sample - crossfade_samples;
    let mut rng = derive_stream_rng(tail.scenario_seed, LATE_TAIL_RNG_PURPOSE, tail.stream_index);
    for (index, sample) in response.iter_mut().enumerate().skip(fade_start) {
        let unit_noise = match tail_noise {
            LateTailNoise::IndependentStream => standard_normal_approx(&mut rng) as f64,
            LateTailNoise::Shared(noise) => noise[index],
        };
        let noise = start_amplitude * envelope(index) * unit_noise;
        if index >= crossover_sample {
            *sample = noise;
        } else {
            // Equal-power (cos²/sin²) fade: the image part is complete here
            // and the noise is uncorrelated with it, so energy is preserved.
            let progress = (index - fade_start) as f64 / crossfade_samples as f64;
            let angle = std::f64::consts::FRAC_PI_2 * progress;
            *sample = *sample * angle.cos() + noise * angle.sin();
        }
    }
    Ok(LateTailOutcome::Applied {
        crossover_s: crossover_sample as f64 / sample_rate_hz,
        rt60_s: tail.rt60_s,
        start_amplitude,
    })
}
