//! Bird entities in the session picture, with two horizontal
//! uncertainties: the published contour's radius (v6, geographic, at the
//! contour's σ multiplier, map anchor error included) for drawing the
//! ring, and the relative 1σ (v8, no anchor term) the Live screen gates
//! "pinpointed" on: a position whose relative σ exceeds the screen's limit
//! falls back to a direction or "heard nearby" instead of a confident dot.
//! Gating on the contour radius would hide good fixes behind GNSS error
//! the phones' relative geometry does not have.

use minimappr_core::protocol::detection_messages::BirdEntityUpdate;

use super::FieldEntityState;
use crate::mesh_device_classification::FieldSpeciesScore;

/// The call an entity's current position was determined for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct EntityPlacement {
    pub(super) call_id: u64,
    /// When that call was heard, on the island's reference clock; `None`
    /// when a later call had already been heard, which is all the update tells.
    pub(super) heard_reference_sample_index: Option<u64>,
    pub(super) logged_epoch: Option<u32>,
}

/// An entity's latest update, and what its position belongs to.
#[derive(Debug)]
pub(super) struct PictureEntityEntry {
    pub(super) update: BirdEntityUpdate,
    pub(super) logged_epoch: Option<u32>,
    pub(super) placement: Option<EntityPlacement>,
}

impl PictureEntityEntry {
    /// `update` as it follows `previous`. The host advances "last heard" for a
    /// call it could not locate and logs the old position again, so only a
    /// position that differs from the previous one belongs to the update's call.
    /// A move without a call (maintenance) belongs to none this phone can name.
    pub(super) fn following(previous: Option<&Self>, update: BirdEntityUpdate, logged_epoch: Option<u32>) -> Self {
        let placement = update.position_east_north_up_m.and_then(|position| match previous {
            Some(previous) if previous.update.position_east_north_up_m == Some(position) => previous.placement,
            // The host names the update's own call last, after calls it re-attributed.
            _ if update.just_sang => {
                update.attributed_call_sources.last().map(|source| Self::placed_by(source.call_id, previous, &update, logged_epoch))
            }
            _ => None,
        });
        Self { update, logged_epoch, placement }
    }

    /// The update's "last heard" is its call's time only if the call advanced it
    /// (or is a further source of the call that did).
    fn placed_by(call_id: u64, previous: Option<&Self>, update: &BirdEntityUpdate, logged_epoch: Option<u32>) -> EntityPlacement {
        let same_call = previous.and_then(|previous| previous.placement).filter(|placement| placement.call_id == call_id);
        let advanced = previous.is_none_or(|previous| update.last_heard_reference_sample_index > previous.update.last_heard_reference_sample_index);
        same_call.unwrap_or(EntityPlacement {
            call_id,
            heard_reference_sample_index: advanced.then_some(update.last_heard_reference_sample_index),
            logged_epoch,
        })
    }
}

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
    /// σ (default 2.465, ≈ 95 % in 2-D), not 1σ. `None` without a position or a
    /// contour. For drawing; never compare it with a 1σ limit.
    #[uniffi(default = None)]
    pub horizontal_position_uncertainty_m: Option<f64>,
    /// v8: 1σ semi-major axis (metres) of the calibrated fix covariance in
    /// the island's relative frame, without the map anchor's error. What a
    /// "pinpointed" gate should compare with a 1σ limit.
    #[uniffi(default = None)]
    pub relative_horizontal_sigma_m: Option<f64>,
    /// The call the position was determined for, which can be older than the
    /// entity's last call. `None`: not known; never assume it is the latest.
    #[uniffi(default = None)]
    pub position_call_id: Option<u64>,
    /// When that call was heard, on the session clock; `None` when unknown.
    #[uniffi(default = None)]
    pub position_session_time_ns: Option<i64>,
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
            relative_horizontal_sigma_m: None,
            attributed_call_sources: Vec::new(),
            detached_call_sources: Vec::new(),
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
