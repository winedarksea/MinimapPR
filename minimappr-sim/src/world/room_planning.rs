//! Resolves a `RoomSpec` into a concrete `PlannedRoom` (absorption derived
//! once, image-source set enumerated once) and renders per (source, mic)
//! impulse responses from it. `room_render_planning` builds the render plan on it.

use crate::physics::fractional_delay::FractionalDelayKernelConfig;
use crate::physics::geometry::Vec3;
use crate::render::room_impulse_response::{
    enumerate_image_sources, synthesize_room_impulse_response, uniform_absorption_for_rt60,
    ImageSource, LateReverberationTailConfig, ReverberationFormula, RoomImpulseResponse,
    RoomImpulseResponseConfig, ShoeboxRoom, WALL_COUNT,
};
use crate::scenario::room::{RoomLateTailSpec, RoomSpec};

/// Where the wall absorption came from (recorded for ground truth).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RoomAbsorptionProvenance {
    Uniform,
    PerWall,
    DerivedFromRt60Target { target_rt60_s: f64 },
}

#[derive(Clone, Debug)]
pub struct PlannedRoom {
    pub room: ShoeboxRoom,
    pub absorption_provenance: RoomAbsorptionProvenance,
    pub reverberation_formula: ReverberationFormula,
    /// RT60 under `reverberation_formula`; also the late tail's decay.
    pub predicted_rt60_s: f64,
    pub max_reflection_order: u32,
    /// All images up to `max_reflection_order`, direct path first.
    pub image_sources: Vec<ImageSource>,
    pub late_tail: Option<RoomLateTailSpec>,
    pub impulse_response_length_s: f64,
}

/// Renderer-side settings for turning a planned room into IRs.
#[derive(Clone, Debug)]
pub struct RoomImpulseResponseRequest {
    pub sample_rate_hz: f64,
    pub fractional_delay: FractionalDelayKernelConfig,
    pub minimum_path_length_m: f64,
    /// See `RoomImpulseResponseConfig::minimum_reflection_order`.
    pub minimum_reflection_order: u32,
    pub scenario_seed: u64,
}

/// A labelled point in site ENU metres (source or mic).
#[derive(Clone, Copy, Debug)]
pub struct RoomPoint<'a> {
    pub id: &'a str,
    pub position_m: Vec3,
}

#[derive(Clone, Debug)]
pub struct PlannedRoomImpulseResponse {
    pub source_id: String,
    pub receiver_id: String,
    pub response: RoomImpulseResponse,
}

pub fn plan_room(spec: &RoomSpec, speed_of_sound_mps: f64) -> Result<PlannedRoom, String> {
    spec.validate()?;
    let unit_room = ShoeboxRoom::new(spec.origin_m, spec.dimensions_m, [0.0; WALL_COUNT])?;
    let absorption = &spec.absorption;
    let (coefficients, absorption_provenance) = if let Some(alpha) = absorption.uniform {
        ([alpha; WALL_COUNT], RoomAbsorptionProvenance::Uniform)
    } else if let Some(per_wall) = absorption.per_wall {
        (per_wall.as_wall_array(), RoomAbsorptionProvenance::PerWall)
    } else {
        let target_rt60_s = absorption
            .rt60_target_s
            .expect("RoomSpec::validate guarantees one absorption form");
        let alpha = uniform_absorption_for_rt60(
            unit_room.volume_m3(),
            unit_room.surface_area_m2(),
            target_rt60_s,
            spec.reverberation_formula,
            speed_of_sound_mps,
        )?;
        (
            [alpha; WALL_COUNT],
            RoomAbsorptionProvenance::DerivedFromRt60Target { target_rt60_s },
        )
    };
    let room = ShoeboxRoom::new(spec.origin_m, spec.dimensions_m, coefficients)?;
    let predicted_rt60_s = room.predicted_rt60_s(spec.reverberation_formula, speed_of_sound_mps);
    let impulse_response_length_s = match spec.impulse_response_length_s {
        Some(length) => length,
        None if predicted_rt60_s.is_finite() => {
            spec.impulse_response_length_rt60_multiple * predicted_rt60_s
        }
        None => {
            return Err(
                "room has no absorption (infinite RT60): set impulse_response_length_s".into(),
            )
        }
    };
    if spec.late_tail.enabled && !predicted_rt60_s.is_finite() {
        return Err("room late tail needs a finite RT60 (some wall absorption)".into());
    }
    Ok(PlannedRoom {
        image_sources: enumerate_image_sources(&room, spec.max_reflection_order),
        room,
        absorption_provenance,
        reverberation_formula: spec.reverberation_formula,
        predicted_rt60_s,
        max_reflection_order: spec.max_reflection_order,
        late_tail: spec.late_tail.enabled.then(|| spec.late_tail.clone()),
        impulse_response_length_s,
    })
}

impl PlannedRoom {
    /// IR for one pair; `stream_index` keys its independent late-tail noise.
    pub fn impulse_response(
        &self,
        source_m: Vec3,
        mic_m: Vec3,
        speed_of_sound_mps: f64,
        request: &RoomImpulseResponseRequest,
        stream_index: u64,
    ) -> Result<RoomImpulseResponse, String> {
        let config = RoomImpulseResponseConfig {
            sample_rate_hz: request.sample_rate_hz,
            speed_of_sound_mps,
            length_s: self.impulse_response_length_s,
            minimum_path_length_m: request.minimum_path_length_m,
            fractional_delay: request.fractional_delay,
            minimum_reflection_order: request.minimum_reflection_order,
            late_tail: self
                .late_tail
                .as_ref()
                .map(|tail| LateReverberationTailConfig {
                    rt60_s: self.predicted_rt60_s,
                    matching_window_s: tail.matching_window_s,
                    crossfade_s: tail.crossfade_s,
                    scenario_seed: request.scenario_seed,
                    stream_index,
                }),
        };
        synthesize_room_impulse_response(
            &self.room,
            &self.image_sources,
            self.max_reflection_order,
            source_m,
            mic_m,
            &config,
        )
    }
}

/// IRs for every (source, receiver) pair, source-major; pair (s, r) uses
/// late-tail stream s·R + r. Callers needing streams that stay stable when
/// the point lists change should call `impulse_response` with their own keys.
pub fn plan_room_impulse_responses(
    planned_room: &PlannedRoom,
    sources: &[RoomPoint],
    receivers: &[RoomPoint],
    speed_of_sound_mps: f64,
    request: &RoomImpulseResponseRequest,
) -> Result<Vec<PlannedRoomImpulseResponse>, String> {
    let mut responses = Vec::with_capacity(sources.len() * receivers.len());
    for (source_index, source) in sources.iter().enumerate() {
        for (receiver_index, receiver) in receivers.iter().enumerate() {
            let stream_index = (source_index * receivers.len() + receiver_index) as u64;
            let response = planned_room
                .impulse_response(
                    source.position_m,
                    receiver.position_m,
                    speed_of_sound_mps,
                    request,
                    stream_index,
                )
                .map_err(|e| format!("room IR {} -> {}: {e}", source.id, receiver.id))?;
            responses.push(PlannedRoomImpulseResponse {
                source_id: source.id.to_string(),
                receiver_id: receiver.id.to_string(),
                response,
            });
        }
    }
    Ok(responses)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt60_target_derives_uniform_absorption_and_length() {
        let spec = RoomSpec::from_toml_str(
            "dimensions_m = [5.0, 4.0, 3.0]\nmax_reflection_order = 3\n[absorption]\nrt60_target_s = 0.6\n",
        )
        .unwrap();
        let planned = plan_room(&spec, 343.0).unwrap();
        assert!((planned.predicted_rt60_s - 0.6).abs() < 1e-12);
        assert!((planned.impulse_response_length_s - 0.9).abs() < 1e-12);
        assert_eq!(
            planned.absorption_provenance,
            RoomAbsorptionProvenance::DerivedFromRt60Target { target_rt60_s: 0.6 }
        );
        assert_eq!(planned.image_sources.len(), 1 + 6 + 18 + 38);
        assert!(planned.image_sources[0].is_direct_path());
    }

    #[test]
    fn rigid_room_needs_explicit_length() {
        let mut spec = RoomSpec::default();
        spec.absorption.uniform = Some(0.0);
        spec.late_tail.enabled = false;
        assert!(plan_room(&spec, 343.0).is_err());
        spec.impulse_response_length_s = Some(0.1);
        assert!(plan_room(&spec, 343.0).is_ok());
    }
}
