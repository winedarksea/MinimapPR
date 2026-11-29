//! Shoebox (rectangular, axis-aligned) room acoustics: the Allen–Berkley
//! image-source method plus an optional stochastic late tail, producing a
//! per (source, mic) impulse response in the same units as the renderer's
//! paths (pressure relative to the 1 m source level, 1/r spreading).
//!
//! Every image is an affine copy of the source (`ImageSource::position_for`)
//! whose gain depends only on how many times it hit each wall, so the same
//! set drives both the exact moving early paths (`PathKind::RoomImage` in
//! `propagation.rs`) and the static late IR (this module) of a room scene.
//! A device's late tails are synthesised jointly so they keep the diffuse
//! field's sinc(kd) inter-mic coherence (`diffuse_coherent_noise`).
//!
//! Wall order in every `[f64; 6]` wall array: x_min, x_max, y_min, y_max,
//! z_min (floor), z_max (ceiling), in room-local axes (= ENU axes).

mod device_impulse_responses;
mod diffuse_coherent_noise;
mod image_sources;
mod impulse_synthesis;
mod schroeder_decay;

use std::f64::consts::LN_10;

use serde::{Deserialize, Serialize};

use crate::physics::geometry::Vec3;
pub use device_impulse_responses::synthesize_device_room_impulse_responses;
pub use diffuse_coherent_noise::{
    diffuse_field_coherence, generate_diffuse_coherent_noise, DiffuseCoherentNoiseRequest,
    DiffuseFieldCoherenceConfig,
};
pub use image_sources::{
    enumerate_image_sources, enumerate_image_sources_in_order_range, ImageSource,
};
pub use impulse_synthesis::{
    synthesize_room_impulse_response, synthesize_room_impulse_response_with_tail_noise,
    ImageArrival, LateReverberationTailConfig, LateTailNoise, LateTailOutcome, RoomImpulseResponse,
    RoomImpulseResponseConfig,
};
pub use schroeder_decay::{
    measure_reverberation_time, schroeder_energy_decay_curve_db, ReverberationTimeEstimate,
};

pub const WALL_COUNT: usize = 6;
pub const WALL_NAMES: [&str; WALL_COUNT] = ["x_min", "x_max", "y_min", "y_max", "floor", "ceiling"];

/// ln(10^6): a 60 dB energy decay expressed in nepers of energy.
const SIXTY_DECIBEL_ENERGY_DECAY_NEPERS: f64 = 6.0 * LN_10;
/// Diffuse-field energy flux onto unit wall area is c·E/4 (Sabine's 4V/S
/// mean free path), hence T60 = 4·6 ln10 · V / (c · A).
const DIFFUSE_FIELD_WALL_FLUX_DIVISOR: f64 = 4.0;

/// Diffuse-field reverberation formula used both to predict a room's RT60
/// and to invert a target RT60 into a uniform absorption coefficient.
/// Neither includes air absorption (4mV); at room scale it is small below
/// ~4 kHz and the renderer applies ISO 9613-1 per path separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReverberationFormula {
    /// T60 = 24 ln10 V / (c Σ S_i α_i). Accurate for low mean absorption.
    Sabine,
    /// T60 = 24 ln10 V / (−c S ln(1 − ᾱ)). Better for absorbent rooms.
    Eyring,
}

/// RT60 numerator 24 ln10 · V / c, shared by both formulas.
fn reverberation_time_numerator(volume_m3: f64, speed_of_sound_mps: f64) -> f64 {
    DIFFUSE_FIELD_WALL_FLUX_DIVISOR * SIXTY_DECIBEL_ENERGY_DECAY_NEPERS * volume_m3
        / speed_of_sound_mps
}

/// Uniform absorption coefficient that gives `target_rt60_s` in a room of
/// this volume/surface under `formula`. Errors when the target needs α > 1
/// (Sabine) or is unreachable.
pub fn uniform_absorption_for_rt60(
    volume_m3: f64,
    surface_area_m2: f64,
    target_rt60_s: f64,
    formula: ReverberationFormula,
    speed_of_sound_mps: f64,
) -> Result<f64, String> {
    if !(target_rt60_s.is_finite() && target_rt60_s > 0.0) {
        return Err(format!(
            "RT60 target {target_rt60_s} s must be positive and finite"
        ));
    }
    let equivalent_absorption_per_area =
        reverberation_time_numerator(volume_m3, speed_of_sound_mps)
            / (surface_area_m2 * target_rt60_s);
    let coefficient = match formula {
        ReverberationFormula::Sabine => equivalent_absorption_per_area,
        ReverberationFormula::Eyring => 1.0 - (-equivalent_absorption_per_area).exp(),
    };
    if !(coefficient > 0.0 && coefficient <= 1.0) {
        return Err(format!(
            "RT60 target {target_rt60_s} s is too short for this room under {formula:?} \
             (needs absorption coefficient {coefficient:.3} > 1)"
        ));
    }
    Ok(coefficient)
}

/// Rigid-geometry shoebox room: corner at `origin_m`, extent `dimensions_m`
/// along +x/+y/+z, broadband energy absorption coefficient per wall.
#[derive(Clone, Debug, PartialEq)]
pub struct ShoeboxRoom {
    pub origin_m: Vec3,
    pub dimensions_m: Vec3,
    pub wall_absorption_coefficients: [f64; WALL_COUNT],
}

impl ShoeboxRoom {
    pub fn new(
        origin_m: Vec3,
        dimensions_m: Vec3,
        wall_absorption_coefficients: [f64; WALL_COUNT],
    ) -> Result<Self, String> {
        if dimensions_m.iter().any(|d| !(d.is_finite() && *d > 0.0)) {
            return Err(format!(
                "room dimensions {dimensions_m:?} must be positive and finite"
            ));
        }
        if origin_m.iter().any(|v| !v.is_finite()) {
            return Err(format!("room origin {origin_m:?} must be finite"));
        }
        for (name, alpha) in WALL_NAMES.iter().zip(wall_absorption_coefficients) {
            if !(0.0..=1.0).contains(&alpha) {
                return Err(format!(
                    "{name} absorption coefficient {alpha} must be in [0, 1]"
                ));
            }
        }
        Ok(Self {
            origin_m,
            dimensions_m,
            wall_absorption_coefficients,
        })
    }

    pub fn volume_m3(&self) -> f64 {
        self.dimensions_m.iter().product()
    }

    /// Area of each wall, in wall order.
    pub fn wall_areas_m2(&self) -> [f64; WALL_COUNT] {
        let [length_x, length_y, length_z] = self.dimensions_m;
        let (area_x, area_y, area_z) = (
            length_y * length_z,
            length_x * length_z,
            length_x * length_y,
        );
        [area_x, area_x, area_y, area_y, area_z, area_z]
    }

    pub fn surface_area_m2(&self) -> f64 {
        self.wall_areas_m2().iter().sum()
    }

    /// Equivalent absorption area A = Σ S_i α_i (metric sabins).
    pub fn equivalent_absorption_area_m2(&self) -> f64 {
        self.wall_areas_m2()
            .iter()
            .zip(self.wall_absorption_coefficients)
            .map(|(area, alpha)| area * alpha)
            .sum()
    }

    pub fn mean_absorption_coefficient(&self) -> f64 {
        self.equivalent_absorption_area_m2() / self.surface_area_m2()
    }

    /// Predicted RT60 (s); infinite for a perfectly reflective room.
    pub fn predicted_rt60_s(&self, formula: ReverberationFormula, speed_of_sound_mps: f64) -> f64 {
        let effective_absorption_area = match formula {
            ReverberationFormula::Sabine => self.equivalent_absorption_area_m2(),
            ReverberationFormula::Eyring => {
                -self.surface_area_m2() * (1.0 - self.mean_absorption_coefficient()).ln()
            }
        };
        reverberation_time_numerator(self.volume_m3(), speed_of_sound_mps)
            / effective_absorption_area
    }

    /// Pressure reflection coefficient β = √(1 − α) per wall.
    pub fn wall_pressure_reflection_coefficients(&self) -> [f64; WALL_COUNT] {
        self.wall_absorption_coefficients
            .map(|alpha| (1.0 - alpha).sqrt())
    }

    /// Inclusive containment test (sources/mics on a wall are allowed).
    pub fn contains(&self, point_m: Vec3) -> bool {
        (0..3).all(|axis| {
            let local = point_m[axis] - self.origin_m[axis];
            (0.0..=self.dimensions_m[axis]).contains(&local)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEED_OF_SOUND_MPS: f64 = 343.0;

    #[test]
    fn sabine_matches_textbook_constant_and_inverts() {
        let room = ShoeboxRoom::new([0.0; 3], [5.0, 4.0, 3.0], [0.2; WALL_COUNT]).unwrap();
        // Textbook 0.161 V / A at c = 343 m/s.
        let textbook = 0.161 * 60.0 / (94.0 * 0.2);
        let predicted = room.predicted_rt60_s(ReverberationFormula::Sabine, SPEED_OF_SOUND_MPS);
        assert!(
            (predicted - textbook).abs() / textbook < 0.002,
            "{predicted} vs {textbook}"
        );
        for formula in [ReverberationFormula::Sabine, ReverberationFormula::Eyring] {
            let target = room.predicted_rt60_s(formula, SPEED_OF_SOUND_MPS);
            let alpha =
                uniform_absorption_for_rt60(60.0, 94.0, target, formula, SPEED_OF_SOUND_MPS)
                    .unwrap();
            assert!((alpha - 0.2).abs() < 1e-12, "{formula:?}: {alpha}");
        }
    }

    #[test]
    fn eyring_is_shorter_than_sabine_and_unreachable_targets_error() {
        let room = ShoeboxRoom::new([0.0; 3], [10.0, 8.0, 4.0], [0.3; WALL_COUNT]).unwrap();
        let sabine = room.predicted_rt60_s(ReverberationFormula::Sabine, SPEED_OF_SOUND_MPS);
        let eyring = room.predicted_rt60_s(ReverberationFormula::Eyring, SPEED_OF_SOUND_MPS);
        assert!(eyring < sabine);
        let error = uniform_absorption_for_rt60(
            60.0,
            94.0,
            0.01,
            ReverberationFormula::Sabine,
            SPEED_OF_SOUND_MPS,
        );
        assert!(error.is_err());
        assert!(ShoeboxRoom::new([0.0; 3], [1.0, 0.0, 1.0], [0.2; WALL_COUNT]).is_err());
        assert!(ShoeboxRoom::new([0.0; 3], [1.0; 3], [1.2; WALL_COUNT]).is_err());
    }
}
