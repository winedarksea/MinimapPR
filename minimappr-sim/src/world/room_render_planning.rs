//! Resolves a scenario's shoebox room into what the renderer draws (M2's
//! recommended hybrid):
//! - image orders 1..=K as exact moving paths (`PathKind::RoomImage`), so
//!   early reflections keep per-sample geometry and Doppler like every
//!   other path (order 0 is the ordinary direct path);
//! - orders K+1..=N plus the stochastic late tail as one static IR per
//!   (emission, mic), evaluated at mid-emission positions and FFT-convolved
//!   at render time. A device's tails are synthesised jointly, so they keep
//!   the diffuse field's sinc(kd) inter-mic coherence.
//!
//! Everything is planned here, once, so the mixture and every per-source
//! stem render convolve the very same IRs (stems stay additive) and IR
//! errors surface at planning time instead of mid-render.

use std::collections::HashMap;
use std::sync::Arc;

use rayon::prelude::*;

use super::room_planning::{plan_room, PlannedRoom};
use super::{PlannedDevice, PlannedEmission};
use crate::physics::geometry::{add, Vec3};
use crate::render::propagation::PathKind;
use crate::render::room_impulse_response::{
    enumerate_image_sources_in_order_range, synthesize_device_room_impulse_responses,
    DiffuseFieldCoherenceConfig, ImageSource, LateReverberationTailConfig, LateTailOutcome,
    RoomImpulseResponseConfig,
};
use crate::scenario::{RenderConfig, RoomSpec};

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
/// Separates emission and device ids in the stream-index hash.
const STREAM_KEY_SEPARATOR: u8 = 0xff;

/// The static (late) part of one (emission, mic) room response.
#[derive(Clone, Debug)]
pub struct StaticRoomResponse {
    /// Pressure per unit source pressure at 1 m, IR sample k = delay k / fs.
    pub samples: Arc<Vec<f32>>,
    pub late_tail: LateTailOutcome,
    pub image_set_complete_until_s: f64,
    /// Energy-centroid delay × c: the one air-absorption length applied to
    /// the whole static part (a static IR cannot vary absorption per tap).
    pub air_absorption_path_length_m: f64,
}

/// `responses[device][mic]` for one emission.
#[derive(Clone, Debug)]
pub struct EmissionRoomResponses {
    pub responses: Vec<Vec<StaticRoomResponse>>,
}

#[derive(Clone, Debug)]
pub struct RoomRenderPlan {
    pub planned_room: PlannedRoom,
    pub moving_path_max_reflection_order: u32,
    /// Images of order 1..=`moving_path_max_reflection_order`.
    pub moving_path_images: Vec<ImageSource>,
    /// `None` when the static part is empty (no late tail and K = N).
    pub emission_responses: Option<Vec<EmissionRoomResponses>>,
    emission_index_by_id: HashMap<String, usize>,
}

impl RoomRenderPlan {
    /// Exact moving early-reflection paths (direct path excluded).
    pub fn moving_paths(&self) -> impl Iterator<Item = PathKind> + '_ {
        let room = &self.planned_room.room;
        self.moving_path_images
            .iter()
            .map(move |image| PathKind::RoomImage {
                origin_m: room.origin_m,
                axis_sign: image.axis_sign,
                translation_m: image.translation_m,
                reflection_gain: image.reflection_gain,
            })
    }

    /// `Ok(None)` when the room has no static part; an error for an emission
    /// that was not planned (added after `plan_room_rendering`).
    pub fn static_response(
        &self,
        emission_id: &str,
        device_index: usize,
        mic_index: usize,
    ) -> Result<Option<&StaticRoomResponse>, String> {
        let Some(emission_responses) = &self.emission_responses else {
            return Ok(None);
        };
        let index = *self.emission_index_by_id.get(emission_id).ok_or_else(|| {
            format!("emission {emission_id} has no room response: re-run plan_room_rendering")
        })?;
        Ok(Some(
            &emission_responses[index].responses[device_index][mic_index],
        ))
    }

    /// Every static response, emission-major.
    pub fn static_responses(&self) -> impl Iterator<Item = &StaticRoomResponse> {
        self.emission_responses
            .iter()
            .flatten()
            .flat_map(|emission| emission.responses.iter().flatten())
    }
}

/// Late-tail noise key for (emission, device), stable when other emissions
/// or devices are added (mic j is folded in by the coherent generator).
pub fn room_tail_stream_index(emission_id: &str, device_id: &str) -> u64 {
    emission_id
        .bytes()
        .chain(std::iter::once(STREAM_KEY_SEPARATOR))
        .chain(device_id.bytes())
        .fold(FNV_OFFSET_BASIS, |hash, byte| {
            (hash ^ byte as u64).wrapping_mul(FNV_PRIME)
        })
}

/// Shared scene facts the room plan needs.
pub struct RoomRenderContext<'a> {
    pub render: &'a RenderConfig,
    pub sample_rate_hz: f64,
    pub speed_of_sound_mps: f64,
    pub scenario_seed: u64,
}

fn ensure_inside(planned: &PlannedRoom, label: &str, position_m: Vec3) -> Result<(), String> {
    if planned.room.contains(position_m) {
        Ok(())
    } else {
        Err(format!(
            "{label} at {position_m:?} lies outside the room (corner {:?}, size {:?})",
            planned.room.origin_m, planned.room.dimensions_m
        ))
    }
}

/// Trajectories are piecewise linear and the room is convex, so checking
/// every waypoint (plus each mic offset) covers every position in between.
fn ensure_scene_inside_room(
    planned: &PlannedRoom,
    devices: &[PlannedDevice],
    emissions: &[PlannedEmission],
) -> Result<(), String> {
    for device in devices {
        for waypoint in &device.trajectory.waypoints {
            for (mic_index, offset) in device.mic_offsets_m.iter().enumerate() {
                let label = format!("{} mic {mic_index}", device.device_id);
                ensure_inside(planned, &label, add(waypoint.position_m, *offset))?;
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    for emission in emissions {
        if !seen.insert(emission.emission_id.as_str()) {
            return Err(format!(
                "room scenes key late tails by emission id; {} is duplicated",
                emission.emission_id
            ));
        }
        for waypoint in &emission.trajectory.waypoints {
            ensure_inside(planned, &emission.emission_id, waypoint.position_m)?;
        }
    }
    Ok(())
}

fn energy_centroid_delay_s(samples: &[f32], sample_rate_hz: f64) -> f64 {
    let (weighted, total) =
        samples
            .iter()
            .enumerate()
            .fold((0.0f64, 0.0f64), |(weighted, total), (index, &value)| {
                let energy = (value as f64).powi(2);
                (weighted + index as f64 * energy, total + energy)
            });
    if total > 0.0 {
        weighted / total / sample_rate_hz
    } else {
        0.0
    }
}

fn plan_emission_device_responses(
    planned: &PlannedRoom,
    config_template: &RoomImpulseResponseConfig,
    context: &RoomRenderContext,
    emission: &PlannedEmission,
    device: &PlannedDevice,
) -> Result<Vec<StaticRoomResponse>, String> {
    let midpoint_time_s = emission.start_time_s + 0.5 * emission.duration_s(context.sample_rate_hz);
    let source_m = emission.trajectory.position_at(midpoint_time_s);
    let device_m = device.trajectory.position_at(midpoint_time_s);
    let mic_positions_m: Vec<Vec3> = device
        .mic_offsets_m
        .iter()
        .map(|offset| add(device_m, *offset))
        .collect();
    let mut config = config_template.clone();
    if let Some(tail) = config.late_tail.as_mut() {
        tail.stream_index = room_tail_stream_index(&emission.emission_id, &device.device_id);
    }
    let responses = synthesize_device_room_impulse_responses(
        &planned.room,
        &planned.image_sources,
        planned.max_reflection_order,
        source_m,
        &mic_positions_m,
        &config,
        DiffuseFieldCoherenceConfig::default(),
    )
    .map_err(|e| {
        format!(
            "room IR {} -> {}: {e}",
            emission.emission_id, device.device_id
        )
    })?;
    Ok(responses
        .into_iter()
        .map(|response| StaticRoomResponse {
            air_absorption_path_length_m: context.speed_of_sound_mps
                * energy_centroid_delay_s(&response.samples, context.sample_rate_hz),
            samples: Arc::new(response.samples),
            late_tail: response.late_tail,
            image_set_complete_until_s: response.image_set_complete_until_s,
        })
        .collect())
}

/// Plan the room, check that the whole scene is inside it and synthesise
/// every (emission, device, mic) static response in parallel.
pub fn plan_room_rendering(
    spec: &RoomSpec,
    context: &RoomRenderContext,
    devices: &[PlannedDevice],
    emissions: &[PlannedEmission],
) -> Result<RoomRenderPlan, String> {
    let planned = plan_room(spec, context.speed_of_sound_mps)?;
    let moving_order = context.render.room_moving_path_max_reflection_order;
    if moving_order > planned.max_reflection_order {
        return Err(format!(
            "moving-path order {moving_order} exceeds room max_reflection_order {}",
            planned.max_reflection_order
        ));
    }
    ensure_scene_inside_room(&planned, devices, emissions)?;
    let moving_path_images = enumerate_image_sources_in_order_range(&planned.room, 1, moving_order);
    let config_template = RoomImpulseResponseConfig {
        sample_rate_hz: context.sample_rate_hz,
        speed_of_sound_mps: context.speed_of_sound_mps,
        length_s: planned.impulse_response_length_s,
        minimum_path_length_m: context.render.minimum_path_length_m,
        fractional_delay: context.render.kernel_config(),
        minimum_reflection_order: moving_order + 1,
        late_tail: planned
            .late_tail
            .as_ref()
            .map(|tail| LateReverberationTailConfig {
                rt60_s: planned.predicted_rt60_s,
                matching_window_s: tail.matching_window_s,
                crossfade_s: tail.crossfade_s,
                scenario_seed: context.scenario_seed,
                stream_index: 0,
            }),
    };
    let static_part_present =
        config_template.late_tail.is_some() || moving_order < planned.max_reflection_order;
    let emission_responses = if static_part_present {
        Some(
            emissions
                .par_iter()
                .map(|emission| {
                    let responses = devices
                        .iter()
                        .map(|device| {
                            plan_emission_device_responses(
                                &planned,
                                &config_template,
                                context,
                                emission,
                                device,
                            )
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    Ok(EmissionRoomResponses { responses })
                })
                .collect::<Result<Vec<_>, String>>()?,
        )
    } else {
        None
    };
    Ok(RoomRenderPlan {
        emission_index_by_id: emissions
            .iter()
            .enumerate()
            .map(|(index, emission)| (emission.emission_id.clone(), index))
            .collect(),
        planned_room: planned,
        moving_path_max_reflection_order: moving_order,
        moving_path_images,
        emission_responses,
    })
}
