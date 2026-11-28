//! Bird entities in the session picture, with the horizontal uncertainty
//! (v6) the Live screen gates "pinpointed" on: a position whose
//! uncertainty exceeds the screen's limit falls back to a direction or
//! "heard nearby" instead of a confident dot.

use minimappr_core::protocol::detection_messages::BirdEntityUpdate;

use super::FieldEntityState;
use crate::mesh_device_classification::FieldSpeciesScore;

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldPictureEntity {
    pub bird_entity_id: u64,
    pub state: FieldEntityState,
    pub island_id: u32,
    pub east_m: Option<f64>,
    pub north_m: Option<f64>,
    pub up_m: Option<f64>,
    /// Bearing fan (ENU azimuth from north, clockwise) when DirectionKnown.
    pub bearing_from_node_id: Option<u32>,
    pub bearing_azimuth_rad: Option<f64>,
    pub bearing_sigma_rad: Option<f64>,
    /// Species belief, highest first (session label ids).
    pub species: Vec<FieldSpeciesScore>,
    pub last_heard_reference_s: f64,
    pub last_heard_session_time_ns: Option<i64>,
    pub event_log_sequence: u64,
    /// v6: semi-major radius (metres) of the host's published likelihood
    /// contour around the position: the calibrated fix covariance plus the
    /// map anchor's error, at `EntityContourConfig.contour_sigma_multiplier`
    /// σ (≈ 95 % in 2-D). `None` without a position or a contour.
    #[uniffi(default = None)]
    pub horizontal_position_uncertainty_m: Option<f64>,
}

/// The contour is the only covariance the log carries for an entity, so the
/// farthest vertex from the position is its scaled major semi-axis.
pub(super) fn horizontal_position_uncertainty_m(update: &BirdEntityUpdate) -> Option<f64> {
    let position = update.position_east_north_up_m?;
    update
        .likelihood_contour_east_north_m
        .iter()
        .map(|vertex| f64::from(vertex[0] - position[0]).hypot(f64::from(vertex[1] - position[1])))
        .reduce(f64::max)
}

#[cfg(test)]
mod tests {
    use minimappr_core::mesh::config::EntityContourConfig;
    use minimappr_core::mesh::fix_contour::horizontal_covariance_contour;
    use minimappr_core::protocol::wire_codes::BirdEntityState;

    use super::*;

    fn update_with(position: Option<[f32; 3]>, contour: Vec<[f32; 2]>) -> BirdEntityUpdate {
        BirdEntityUpdate {
            bird_entity_id: 1,
            event_log_sequence: 1,
            state: BirdEntityState::Pinpointed,
            island_id: 1,
            position_east_north_up_m: position,
            bearing: None,
            likelihood_contour_east_north_m: contour,
            species_belief: Vec::new(),
            just_sang: true,
            last_heard_reference_sample_index: 0,
        }
    }

    #[test]
    fn uncertainty_is_the_contour_major_semi_axis() {
        let config = EntityContourConfig::default();
        // σ_east 3 m, σ_north 1 m: the major semi-axis is 3 σ-multiplier metres.
        let covariance = [[9.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let contour = horizontal_covariance_contour([10.0, -4.0, 1.0], &covariance, &config);
        let uncertainty = horizontal_position_uncertainty_m(&update_with(Some([10.0, -4.0, 1.0]), contour)).unwrap();
        assert!((uncertainty - 3.0 * config.contour_sigma_multiplier).abs() < 1e-3, "{uncertainty}");
    }

    #[test]
    fn no_position_or_contour_means_unknown() {
        assert_eq!(horizontal_position_uncertainty_m(&update_with(None, vec![[1.0, 1.0]])), None);
        assert_eq!(horizontal_position_uncertainty_m(&update_with(Some([0.0; 3]), Vec::new())), None);
    }
}
