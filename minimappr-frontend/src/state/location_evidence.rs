//! What the evidence of a detection, track or bird says about where it was.
//!
//! Many records carry a position that is not where the sound came from: the
//! node's own position, or a point at an assumed distance along a bearing. This
//! mirrors the server's rule in `minimappr/core/effector_aim_target.py`, so the
//! screen never calls something located that a camera would refuse to aim at.

// The packages that follow 0E use the rest of this module; remove when they have.
#![allow(dead_code)]

use super::detection::Detection;
use super::entities::{
    BirdEntity, ENTITY_STATE_DIRECTION_KNOWN, ENTITY_STATE_HEARD_NEARBY, ENTITY_STATE_PINPOINTED,
};
use super::models::Track;

/// `UNOBSERVABLE_RANGE_MODES` and their legacy names in `core/range_projection.py`:
/// the distance of such a solve is an assumption. `range_bearing_projected`
/// arrives with display mode "localized" all the same.
const ASSUMED_DISTANCE_RANGE_MODES: [&str; 5] = [
    "range_asymptotic",
    "range_boundary",
    "range_bearing_projected",
    "prior_projected",
    "bounded_grid_boundary",
];
/// `TRACKER_LOCALIZABLE_CAPABILITY_TIERS` in `core/position_observation.py`.
const LOCATED_TRACK_CAPABILITY_TIERS: [&str; 2] = ["2d", "full_3d"];
/// The rest of `Track.capability_tier` in `minimappr/models.py`.
const UNLOCATED_TRACK_CAPABILITY_TIERS: [&str; 2] = ["classification_only", "alerting_only"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LocationEvidence {
    /// The position was measured. Only this may be shown as coordinates or a point.
    Located,
    /// A bearing without a measured distance; any stored position is a placeholder.
    DirectionOnly,
    /// A node heard it; any stored position is the node's.
    HeardOnly,
    /// The server did not say. Not the same as located.
    Unknown,
}

impl Detection {
    pub fn location_evidence(&self) -> LocationEvidence {
        match self.spatial_display_mode.as_deref() {
            Some("node_only") => LocationEvidence::HeardOnly,
            Some("bearing_only") => LocationEvidence::DirectionOnly,
            Some("localized") if self.distance_is_assumed() => LocationEvidence::DirectionOnly,
            Some("localized") => LocationEvidence::Located,
            None if self.reporting_modality.as_deref() == Some("omni") => LocationEvidence::HeardOnly,
            _ => LocationEvidence::Unknown,
        }
    }

    fn distance_is_assumed(&self) -> bool {
        self.localization_range_projection_mode
            .as_deref()
            .is_some_and(|mode| ASSUMED_DISTANCE_RANGE_MODES.contains(&mode))
    }

    /// When the shown position was measured. `None` when there is none, or when
    /// the call only gave a direction to a track whose earlier position is shown:
    /// the server does not say when that one was measured.
    pub fn position_measured_ns(&self) -> Option<i64> {
        if self.location_evidence() != LocationEvidence::Located || self.position_is_carried_over_from_track {
            return None;
        }
        self.sound_time_ns
    }
}

impl Track {
    /// `Unknown` until the first REST poll of a track: live events carry no
    /// capability tier. A track has no position time either: `last_update_ns` also
    /// moves when a call only confirms the track.
    pub fn location_evidence(&self) -> LocationEvidence {
        match self.capability_tier.as_deref() {
            Some(tier) if LOCATED_TRACK_CAPABILITY_TIERS.contains(&tier) => LocationEvidence::Located,
            Some(tier) if UNLOCATED_TRACK_CAPABILITY_TIERS.contains(&tier) => LocationEvidence::HeardOnly,
            // Not sent, or a tier this build does not know.
            _ => LocationEvidence::Unknown,
        }
    }
}

impl BirdEntity {
    pub fn location_evidence(&self) -> LocationEvidence {
        match self.state.as_str() {
            ENTITY_STATE_PINPOINTED => LocationEvidence::Located,
            ENTITY_STATE_DIRECTION_KNOWN => LocationEvidence::DirectionOnly,
            ENTITY_STATE_HEARD_NEARBY => LocationEvidence::HeardOnly,
            _ => LocationEvidence::Unknown,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detection(display_mode: Option<&str>, range_mode: Option<&str>) -> Detection {
        Detection {
            spatial_display_mode: display_mode.map(str::to_string),
            localization_range_projection_mode: range_mode.map(str::to_string),
            sound_time_ns: Some(7),
            ..Detection::default()
        }
    }

    #[test]
    fn an_assumed_distance_is_direction_only_although_the_server_displays_it_as_localized() {
        let projected = detection(Some("localized"), Some("range_bearing_projected"));
        assert_eq!(projected.location_evidence(), LocationEvidence::DirectionOnly);
        assert_eq!(projected.position_measured_ns(), None);
        let refined = detection(Some("localized"), Some("range_refined"));
        assert_eq!(refined.location_evidence(), LocationEvidence::Located);
        assert_eq!(refined.position_measured_ns(), Some(7));
    }

    #[test]
    fn missing_or_new_display_modes_are_never_located() {
        assert_eq!(detection(None, None).location_evidence(), LocationEvidence::Unknown);
        assert_eq!(detection(Some("hologram"), None).location_evidence(), LocationEvidence::Unknown);
        assert_eq!(detection(Some("node_only"), None).location_evidence(), LocationEvidence::HeardOnly);
        assert_eq!(detection(Some("bearing_only"), None).location_evidence(), LocationEvidence::DirectionOnly);
    }

    #[test]
    fn a_position_taken_from_the_track_has_no_measurement_time() {
        let mut carried_over = detection(Some("localized"), None);
        carried_over.position_is_carried_over_from_track = true;
        assert_eq!(carried_over.position_measured_ns(), None);
    }

    #[test]
    fn a_track_is_located_only_when_its_capability_tier_says_so() {
        let track = |tier: Option<&str>| -> Track {
            serde_json::from_value(serde_json::json!({"id": "t", "capability_tier": tier})).unwrap()
        };
        assert_eq!(track(Some("full_3d")).location_evidence(), LocationEvidence::Located);
        assert_eq!(track(Some("classification_only")).location_evidence(), LocationEvidence::HeardOnly);
        assert_eq!(track(Some("a_new_tier")).location_evidence(), LocationEvidence::Unknown);
        assert_eq!(track(None).location_evidence(), LocationEvidence::Unknown);
    }
}
