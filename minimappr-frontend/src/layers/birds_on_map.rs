//! Which birds the map draws, and which calls and tracks they stand in for.
//!
//! One bird is one thing on screen, so a drawn bird replaces the call it is linked
//! to and its track (`tracks_on_map` states what must stay visible). Only by id, never by species: another robin is another bird.
//! And only when the bird shows at least as much: a bird that is only heard, or of
//! which only a direction is left, must not take a measured position off the map.

use crate::state::{AppState, BirdEntity, Detection, GeoPoint, LocationEvidence};
use leptos::prelude::*;

#[derive(Clone, Debug, PartialEq)]
struct DrawnBird {
    evidence: LocationEvidence,
    linked_call_id: Option<String>,
    track_id: Option<String>,
}

impl DrawnBird {
    fn shows_as_much_as(&self, other: LocationEvidence) -> bool {
        self.evidence == LocationEvidence::Located || other != LocationEvidence::Located
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BirdsOnMap(Vec<DrawnBird>);

pub(super) fn is_on_earth(geo: &GeoPoint) -> bool {
    (-90.0..=90.0).contains(&geo.lat) && (-180.0..=180.0).contains(&geo.lon)
}

/// Whether the bird's evidence gives the map something to draw.
pub fn bird_can_be_drawn(bird: &BirdEntity) -> bool {
    match bird.location_evidence() {
        LocationEvidence::Located => bird.position_geo.as_ref().is_some_and(is_on_earth),
        LocationEvidence::DirectionOnly => bird.bearing.as_ref().is_some_and(|bearing| {
            bearing.bearing_deg.is_finite()
                && bearing.half_width_deg.is_finite()
                && bearing.origin_geo.as_ref().is_some_and(is_on_earth)
        }),
        LocationEvidence::HeardOnly | LocationEvidence::Unknown => false,
    }
}

/// What the call itself says. A call that took its position from its track gave
/// only a direction.
pub fn own_location_evidence(call: &Detection) -> LocationEvidence {
    match call.location_evidence() {
        LocationEvidence::Located if call.position_is_carried_over_from_track => LocationEvidence::DirectionOnly,
        evidence => evidence,
    }
}

impl BirdsOnMap {
    pub(super) fn new(bird_layer_is_shown: bool, birds: &[BirdEntity]) -> Self {
        if !bird_layer_is_shown {
            return Self::default();
        }
        let drawn = birds.iter().filter(|bird| bird_can_be_drawn(bird)).map(|bird| DrawnBird {
            evidence: bird.location_evidence(),
            linked_call_id: bird.canonical_detection_id.clone(),
            track_id: bird.track_id.clone(),
        });
        Self(drawn.collect())
    }

    pub fn count(&self) -> usize {
        self.0.len()
    }

    pub fn stand_in_for_track(&self, track_id: &str, track_evidence: LocationEvidence) -> bool {
        self.0
            .iter()
            .any(|bird| bird.track_id.as_deref() == Some(track_id) && bird.shows_as_much_as(track_evidence))
    }

    /// The linked call only. A track can merge two birds, so another call of the
    /// bird's track may be another bird's.
    pub fn stand_in_for_call(&self, call: &Detection) -> bool {
        self.0.iter().any(|bird| {
            bird.linked_call_id.as_deref() == Some(call.event_id.as_str())
                && bird.shows_as_much_as(own_location_evidence(call))
        })
    }

    /// For a bird that is drawn in the place of the call's track.
    pub(super) fn show_the_track_of_call(&self, call: &Detection) -> bool {
        call.track_id.as_deref().is_some_and(|id| self.stand_in_for_track(id, own_location_evidence(call)))
    }
}

/// A memo, so that a bird that only sang again redraws neither calls nor tracks.
pub fn birds_on_map(state: &AppState) -> Memo<BirdsOnMap> {
    let (birds, enabled, map_layers) = (state.bird_entities, state.bird_entities_enabled, state.map_layers);
    Memo::new(move |_| {
        let is_shown = enabled.get() && map_layers.with(|layers| layers.bird_entities);
        birds.with(|birds| BirdsOnMap::new(is_shown, birds))
    })
}

#[cfg(test)]
pub(crate) mod test_birds {
    use super::*;

    /// A robin linked to `call-0` and on `track-robin`, with geometry for every state.
    pub fn robin(state: &str) -> BirdEntity {
        serde_json::from_value(serde_json::json!({
            "id": "bird-robin", "state": state, "species_top_label": "American Robin", "species_top_probability": 0.8,
            "canonical_detection_id": "call-0", "track_id": "track-robin", "reporting_node_id": "creek",
            "position_geo": {"lat": 40.0, "lon": -88.0, "alt_m": null},
            "uncertainty_ellipse": {"semi_major_m": 12.0, "semi_minor_m": 5.0, "orientation_deg": 20.0},
            "bearing": {
                "origin_node_id": "creek", "origin_geo": {"lat": 40.001, "lon": -88.0, "alt_m": null},
                "bearing_deg": 90.0, "half_width_deg": 10.0, "range_min_m": null, "range_max_m": null,
            },
            "first_heard_ns": 1, "last_heard_ns": 2, "last_pulse_ns": 2,
        }))
        .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::test_birds::robin;
    use super::*;

    fn call(id: &str, mode: &str, track_id: Option<&str>) -> Detection {
        serde_json::from_value(serde_json::json!({
            "id": id, "label": "American Robin", "spatial_display_mode": mode, "track_id": track_id,
        }))
        .unwrap()
    }

    #[test]
    fn a_located_bird_replaces_its_linked_call_and_no_other_robin() {
        let birds = BirdsOnMap::new(true, &[robin("pinpointed")]);
        assert!(birds.stand_in_for_call(&call("call-0", "localized", None)));
        assert!(!birds.stand_in_for_call(&call("call-7", "localized", None)));
        assert!(!birds.stand_in_for_call(&call("call-7", "localized", Some("track-robin"))));
        assert!(birds.show_the_track_of_call(&call("call-7", "localized", Some("track-robin"))));
        assert!(!birds.stand_in_for_call(&call("call-7", "localized", Some("track-other"))));
    }

    #[test]
    fn a_bird_that_is_not_drawn_replaces_nothing() {
        let mut without_position = robin("pinpointed");
        without_position.position_geo = None;
        let mut without_origin = robin("direction_known");
        without_origin.bearing.as_mut().unwrap().origin_geo = None;
        for birds in [
            BirdsOnMap::new(true, &[robin("heard_nearby")]),
            BirdsOnMap::new(true, &[robin("a_new_state")]),
            BirdsOnMap::new(true, &[without_position, without_origin]),
            BirdsOnMap::new(false, &[robin("pinpointed")]),
        ] {
            assert_eq!(birds.count(), 0);
            assert!(!birds.stand_in_for_call(&call("call-0", "localized", None)));
            assert!(!birds.stand_in_for_track("track-robin", LocationEvidence::Located));
        }
    }

    #[test]
    fn a_direction_does_not_replace_a_measured_position() {
        let birds = BirdsOnMap::new(true, &[robin("direction_known")]);
        assert!(birds.stand_in_for_call(&call("call-0", "bearing_only", None)));
        assert!(!birds.stand_in_for_call(&call("call-0", "localized", None)));
        assert!(!birds.stand_in_for_track("track-robin", LocationEvidence::Located));
        assert!(birds.stand_in_for_track("track-robin", LocationEvidence::Unknown));
    }

    #[test]
    fn birds_without_a_track_do_not_claim_calls_without_a_track() {
        let mut trackless = robin("pinpointed");
        trackless.track_id = None;
        let birds = BirdsOnMap::new(true, &[trackless]);
        assert!(!birds.stand_in_for_call(&call("call-7", "localized", None)));
    }
}
