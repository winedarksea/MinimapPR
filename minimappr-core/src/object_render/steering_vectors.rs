//! Near-field steering vectors in the node-local frame, centroid-referenced.
//!
//! Port of `minimappr/object_render/steering_vectors.py`:
//! `d_m(f) = (r_0 / r_m) * exp(-j 2 pi f (r_m - r_0) / c)` with `r_0` the
//! source distance from the capsule centroid and `r_m` from capsule `m`, so a
//! distortionless beamformer (`w^H d = 1`) outputs the centroid pressure.

use std::f64::consts::PI;

use num_complex::Complex64;

use super::ObjectRenderError;

/// Capsule positions minus their centroid (`centroid_relative_microphone_positions`).
pub fn centroid_relative_microphone_positions(
    microphone_positions_m: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>, ObjectRenderError> {
    if microphone_positions_m.len() < 2 {
        return Err(ObjectRenderError::InvalidInput(format!(
            "microphone positions must be (M>=2, 3), got {} capsules",
            microphone_positions_m.len()
        )));
    }
    let count = microphone_positions_m.len() as f64;
    let mut centroid = [0.0f64; 3];
    for position in microphone_positions_m {
        for axis in 0..3 {
            centroid[axis] += position[axis];
        }
    }
    for axis in centroid.iter_mut() {
        *axis /= count;
    }
    Ok(microphone_positions_m
        .iter()
        .map(|position| [position[0] - centroid[0], position[1] - centroid[1], position[2] - centroid[2]])
        .collect())
}

fn distance_m(first: [f64; 3], second: [f64; 3]) -> f64 {
    ((first[0] - second[0]).powi(2) + (first[1] - second[1]).powi(2) + (first[2] - second[2]).powi(2)).sqrt()
}

/// Capsule layout + STFT bin frequencies of one node.
#[derive(Debug, Clone)]
pub struct ArraySteeringGeometry {
    pub centred_microphone_positions_m: Vec<[f64; 3]>,
    pub frequencies_hz: Vec<f64>,
    pub speed_of_sound_mps: f64,
}

impl ArraySteeringGeometry {
    pub fn new(
        microphone_positions_node_local_m: &[[f64; 3]],
        frequencies_hz: Vec<f64>,
        speed_of_sound_mps: f64,
    ) -> Result<Self, ObjectRenderError> {
        if !(speed_of_sound_mps > 0.0) {
            return Err(ObjectRenderError::InvalidInput("speed_of_sound_mps must be > 0".into()));
        }
        Ok(Self {
            centred_microphone_positions_m: centroid_relative_microphone_positions(microphone_positions_node_local_m)?,
            frequencies_hz,
            speed_of_sound_mps,
        })
    }

    pub fn channel_count(&self) -> usize {
        self.centred_microphone_positions_m.len()
    }

    pub fn bin_count(&self) -> usize {
        self.frequencies_hz.len()
    }

    /// Steering for one centroid-relative source position: (bins x channels), row-major.
    pub fn steering(&self, source_position_m: [f64; 3]) -> Result<Vec<Complex64>, ObjectRenderError> {
        let reference_distance = distance_m(source_position_m, [0.0; 3]);
        if !(reference_distance > 0.0) {
            return Err(ObjectRenderError::InvalidInput(
                "source position coincides with the array centroid".into(),
            ));
        }
        let channels = self.channel_count();
        let capsule_terms: Vec<(f64, f64)> = self
            .centred_microphone_positions_m
            .iter()
            .map(|&capsule| {
                let capsule_distance = distance_m(source_position_m, capsule);
                (
                    reference_distance / capsule_distance,
                    (capsule_distance - reference_distance) / self.speed_of_sound_mps,
                )
            })
            .collect();
        let mut steering = Vec::with_capacity(self.bin_count() * channels);
        for &frequency_hz in &self.frequencies_hz {
            for &(amplitude, excess_delay_s) in &capsule_terms {
                let phase = -2.0 * PI * frequency_hz * excess_delay_s;
                steering.push(Complex64::from_polar(amplitude, phase));
            }
        }
        Ok(steering)
    }
}

/// Great-circle angle (degrees) between two positions seen from the centroid.
pub fn angular_separation_deg(first_position_m: [f64; 3], second_position_m: [f64; 3]) -> f64 {
    let dot: f64 = (0..3).map(|axis| first_position_m[axis] * second_position_m[axis]).sum();
    let cosine = dot / (distance_m(first_position_m, [0.0; 3]) * distance_m(second_position_m, [0.0; 3]));
    cosine.clamp(-1.0, 1.0).acos().to_degrees()
}
