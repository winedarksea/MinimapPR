//! Impulse responses from one source to every mic of one device, sharing a
//! spatially coherent late tail (see `diffuse_coherent_noise`). The image
//! part of each response is exact per mic; only the stochastic tail is
//! synthesised jointly so its inter-mic coherence is that of a diffuse field.

use super::diffuse_coherent_noise::{
    generate_diffuse_coherent_noise, DiffuseCoherentNoiseRequest, DiffuseFieldCoherenceConfig,
};
use super::image_sources::ImageSource;
use super::impulse_synthesis::{
    synthesize_room_impulse_response_with_tail_noise, LateTailNoise, RoomImpulseResponse,
    RoomImpulseResponseConfig,
};
use super::ShoeboxRoom;
use crate::physics::geometry::Vec3;

/// One response per entry of `mic_positions_m`, in order. With a late tail,
/// `config.late_tail.stream_index` keys the device's joint noise streams.
pub fn synthesize_device_room_impulse_responses(
    room: &ShoeboxRoom,
    images: &[ImageSource],
    max_reflection_order: u32,
    source_m: Vec3,
    mic_positions_m: &[Vec3],
    config: &RoomImpulseResponseConfig,
    coherence: DiffuseFieldCoherenceConfig,
) -> Result<Vec<RoomImpulseResponse>, String> {
    let shared_noise = match &config.late_tail {
        None => None,
        Some(tail) => Some(generate_diffuse_coherent_noise(
            &DiffuseCoherentNoiseRequest {
                mic_positions_m,
                sample_count: (config.length_s * config.sample_rate_hz).ceil() as usize,
                sample_rate_hz: config.sample_rate_hz,
                speed_of_sound_mps: config.speed_of_sound_mps,
                scenario_seed: tail.scenario_seed,
                stream_index: tail.stream_index,
                coherence,
            },
        )?),
    };
    mic_positions_m
        .iter()
        .enumerate()
        .map(|(mic_index, &mic_m)| {
            let tail_noise = match &shared_noise {
                Some(noise) => LateTailNoise::Shared(&noise[mic_index]),
                None => LateTailNoise::IndependentStream,
            };
            synthesize_room_impulse_response_with_tail_noise(
                room,
                images,
                max_reflection_order,
                source_m,
                mic_m,
                config,
                tail_noise,
            )
        })
        .collect()
}
