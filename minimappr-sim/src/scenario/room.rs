//! Optional shoebox room for indoor scenes (serde / TOML `[room]`).
//!
//! ```toml
//! [room]
//! dimensions_m = [5.0, 4.0, 3.0]
//! origin_m = [-2.5, -2.0, 0.0]      # room corner (min x, y, z) in site ENU
//! max_reflection_order = 12
//! reverberation_formula = "sabine"  # or "eyring"
//! [room.absorption]
//! uniform = 0.2                     # exactly one of: uniform, per_wall, rt60_target_s
//! [room.late_tail]
//! enabled = true
//! ```
//!
//! Inside a room the floor is a wall: the scene's open-air `ground` image
//! must be disabled when the room is wired in, or the floor bounce doubles.

use serde::{Deserialize, Serialize};

use crate::physics::geometry::Vec3;
pub use crate::render::room_impulse_response::ReverberationFormula;

/// Per-wall broadband energy absorption coefficients α ∈ [0, 1].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WallAbsorptionCoefficients {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub floor: f64,
    pub ceiling: f64,
}

impl WallAbsorptionCoefficients {
    /// In `room_impulse_response` wall order.
    pub fn as_wall_array(&self) -> [f64; 6] {
        [
            self.x_min,
            self.x_max,
            self.y_min,
            self.y_max,
            self.floor,
            self.ceiling,
        ]
    }
}

/// How wall absorption is specified; exactly one field must be set.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoomAbsorptionSpec {
    /// Same α on all six walls.
    pub uniform: Option<f64>,
    pub per_wall: Option<WallAbsorptionCoefficients>,
    /// Uniform α derived from this RT60 via `reverberation_formula`.
    pub rt60_target_s: Option<f64>,
}

/// Stochastic late tail replacing the part of the response beyond the
/// image set's completeness time (see `LateReverberationTailConfig`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoomLateTailSpec {
    pub enabled: bool,
    /// Long enough to average several sparse early reflections.
    pub matching_window_s: f64,
    pub crossfade_s: f64,
}

impl Default for RoomLateTailSpec {
    fn default() -> Self {
        Self {
            enabled: true,
            matching_window_s: 0.02,
            crossfade_s: 0.005,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoomSpec {
    pub dimensions_m: Vec3,
    /// Room corner with the smallest x, y, z (site ENU metres).
    pub origin_m: Vec3,
    pub absorption: RoomAbsorptionSpec,
    /// Image-source cut-off; image count grows ~ (4/3)·N³.
    pub max_reflection_order: u32,
    pub reverberation_formula: ReverberationFormula,
    pub late_tail: RoomLateTailSpec,
    /// Explicit IR length; `None` = `impulse_response_length_rt60_multiple` × predicted RT60.
    pub impulse_response_length_s: Option<f64>,
    /// 1.5 × RT60 reaches −90 dB, well below any scene's noise floor.
    pub impulse_response_length_rt60_multiple: f64,
}

impl Default for RoomSpec {
    fn default() -> Self {
        Self {
            dimensions_m: [5.0, 4.0, 3.0],
            origin_m: [0.0; 3],
            absorption: RoomAbsorptionSpec {
                uniform: Some(0.2),
                ..RoomAbsorptionSpec::default()
            },
            max_reflection_order: 12,
            reverberation_formula: ReverberationFormula::Sabine,
            late_tail: RoomLateTailSpec::default(),
            impulse_response_length_s: None,
            impulse_response_length_rt60_multiple: 1.5,
        }
    }
}

impl RoomSpec {
    pub fn from_toml_str(text: &str) -> Result<Self, String> {
        let spec: RoomSpec = toml::from_str(text).map_err(|e| format!("room TOML: {e}"))?;
        spec.validate()?;
        Ok(spec)
    }

    /// Structural checks; physical ranges (α ∈ [0, 1], reachable RT60) are
    /// checked when the room is planned.
    pub fn validate(&self) -> Result<(), String> {
        let given = [
            self.absorption.uniform.is_some(),
            self.absorption.per_wall.is_some(),
            self.absorption.rt60_target_s.is_some(),
        ];
        if given.iter().filter(|&&set| set).count() != 1 {
            return Err(
                "room.absorption needs exactly one of uniform, per_wall, rt60_target_s".into(),
            );
        }
        if self
            .dimensions_m
            .iter()
            .any(|d| !(d.is_finite() && *d > 0.0))
        {
            return Err(format!(
                "room.dimensions_m {:?} must be positive",
                self.dimensions_m
            ));
        }
        if let Some(length) = self.impulse_response_length_s {
            if !(length.is_finite() && length > 0.0) {
                return Err("room.impulse_response_length_s must be positive".into());
            }
        }
        if !(self.impulse_response_length_rt60_multiple.is_finite()
            && self.impulse_response_length_rt60_multiple > 0.0)
        {
            return Err("room.impulse_response_length_rt60_multiple must be positive".into());
        }
        if self.late_tail.enabled
            && !(self.late_tail.matching_window_s > 0.0 && self.late_tail.crossfade_s >= 0.0)
        {
            return Err("room.late_tail windows must be positive".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_each_absorption_form_and_rejects_ambiguity() {
        let uniform = RoomSpec::from_toml_str(
            "dimensions_m = [5.0, 4.0, 3.0]\n[absorption]\nuniform = 0.3\n",
        )
        .unwrap();
        assert_eq!(uniform.absorption.uniform, Some(0.3));
        assert_eq!(uniform.max_reflection_order, 12);

        let per_wall = RoomSpec::from_toml_str(
            "dimensions_m = [6.0, 5.0, 3.0]\nreverberation_formula = \"eyring\"\n\
             [absorption.per_wall]\nx_min = 0.1\nx_max = 0.1\ny_min = 0.2\ny_max = 0.2\nfloor = 0.05\nceiling = 0.6\n",
        )
        .unwrap();
        assert_eq!(per_wall.reverberation_formula, ReverberationFormula::Eyring);
        assert_eq!(
            per_wall.absorption.per_wall.unwrap().as_wall_array()[5],
            0.6
        );

        let both = "[absorption]\nuniform = 0.3\nrt60_target_s = 0.5\n";
        assert!(RoomSpec::from_toml_str(both).is_err());
        assert!(RoomSpec::from_toml_str("[absorption]\n").is_err());
        assert!(RoomSpec::from_toml_str("unknown_key = 1\n[absorption]\nuniform = 0.3\n").is_err());
    }
}
