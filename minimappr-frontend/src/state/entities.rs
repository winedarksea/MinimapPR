//! Field Mode bird entities (`GET /api/v1/entities`, `{"type":"entity"}` on
//! `/ws/live`). One bird is one entity that moves Heard nearby -> Direction
//! known -> Pinpointed; the tray lists heard-nearby entities and the map draws
//! only the spatial ones (fans and points), never an omni pin.

use crate::state::GeoPoint;
use serde::Deserialize;

pub const ENTITY_STATE_HEARD_NEARBY: &str = "heard_nearby";
pub const ENTITY_STATE_DIRECTION_KNOWN: &str = "direction_known";
pub const ENTITY_STATE_PINPOINTED: &str = "pinpointed";

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct BirdEntityBearing {
    pub origin_node_id: String,
    pub origin_geo: Option<GeoPoint>,
    pub bearing_deg: f64,
    pub half_width_deg: f64,
    pub range_min_m: Option<f64>,
    pub range_max_m: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct BirdEntityUncertaintyEllipse {
    pub semi_major_m: f64,
    pub semi_minor_m: f64,
    pub orientation_deg: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct BirdEntity {
    pub id: String,
    pub state: String,
    pub species_top_label: String,
    pub species_top_probability: f64,
    pub reporting_node_id: Option<String>,
    #[serde(default)]
    pub reporting_node_ids: Vec<String>,
    pub position_geo: Option<GeoPoint>,
    pub horizontal_uncertainty_m: Option<f64>,
    pub uncertainty_ellipse: Option<BirdEntityUncertaintyEllipse>,
    pub bearing: Option<BirdEntityBearing>,
    pub track_id: Option<String>,
    /// The detection a person can open and review for this bird. `None`: there is
    /// none; never look for one by species name.
    pub canonical_detection_id: Option<String>,
    pub first_heard_ns: i64,
    pub last_heard_ns: i64,
    /// When the shown position or direction was measured; older than
    /// `last_heard_ns` when later calls gave neither.
    pub last_spatial_update_ns: Option<i64>,
    pub last_pulse_ns: i64,
    #[serde(default)]
    pub detection_count: u32,
    #[serde(default)]
    pub absorbed_detection_count: u32,
}

impl BirdEntity {
    pub fn is_heard_nearby(&self) -> bool {
        self.state == ENTITY_STATE_HEARD_NEARBY
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct BirdEntityEvent {
    pub event: String,
    pub entity: BirdEntity,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BirdEntityListResponse {
    pub enabled: bool,
    #[serde(default)]
    pub entities: Vec<BirdEntity>,
}

/// Apply one live event to the entity list (upsert, or remove on expiry).
pub fn apply_bird_entity_event(entities: &mut Vec<BirdEntity>, event: BirdEntityEvent) {
    entities.retain(|existing| existing.id != event.entity.id);
    if event.event != "expired" {
        entities.push(event.entity);
    }
    entities.sort_by(|a, b| b.last_heard_ns.cmp(&a.last_heard_ns));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heard_robin() -> serde_json::Value {
        serde_json::json!({
            "id": "entity-1", "state": "pinpointed", "species_top_label": "American Robin",
            "species_top_probability": 0.8, "first_heard_ns": 1, "last_heard_ns": 9, "last_pulse_ns": 9,
        })
    }

    #[test]
    fn a_bird_decodes_with_and_without_its_call_and_position_time() {
        let bird: BirdEntity = serde_json::from_value(heard_robin()).unwrap();
        assert_eq!((bird.canonical_detection_id, bird.last_spatial_update_ns), (None, None));

        let mut linked = heard_robin();
        linked["canonical_detection_id"] = "call-0".into();
        linked["last_spatial_update_ns"] = 5.into();
        let event = serde_json::json!({
            "type": "entity", "event": "updated", "previous_state": null, "entity": linked, "server_time_ns": 10,
        });
        let crate::state::LiveEvent::Entity(event) = serde_json::from_value(event).unwrap() else {
            panic!("expected an entity event");
        };
        assert_eq!(event.entity.canonical_detection_id.as_deref(), Some("call-0"));
        assert_eq!(event.entity.last_spatial_update_ns, Some(5));
        assert_eq!(event.entity.last_heard_ns, 9);
    }
}
