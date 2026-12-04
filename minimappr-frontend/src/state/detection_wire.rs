//! Wire decoding for `Detection`: accepts both the flat REST shape and the
//! nested live-event shape.
//!
//! REST (`/api/v1/detections`) serves a flat `DetectionEvent` dump. The live
//! emitters (`fusion_node._process_rules_and_delivery`, `main._api_live_db_poll_loop`)
//! instead send `{"type":"detection", "detection": {<DetectionEvent>}, "position":
//! {"local_m", "geo"}, "provenance": {"track_id"}, ...}`. Reading only top-level
//! keys left label/confidence/position/track_id `None` for every live detection,
//! so the shape is normalised to flat before the typed decode.

use super::models::{ContributorSummary, Detection, GeoPoint};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};

/// Keys of the live envelope that are not detection fields.
const LIVE_ENVELOPE_KEYS: [&str; 6] = [
    "detection",
    "position",
    "provenance",
    "track",
    "type",
    "server_time_ns",
];

/// `(canonical, alias)` pairs declared on `DetectionWire`. serde rejects an
/// object carrying both, which the merge below can produce (the envelope has
/// `node_id`, the nested record `source_node_id`), so the alias is dropped.
const ALIASED_FIELD_PAIRS: [(&str, &str); 2] = [("node_id", "source_node_id"), ("received_ns", "tor_ns")];

#[derive(Deserialize)]
struct DetectionWire {
    event_id: Option<String>,
    id: Option<String>,
    #[serde(alias = "source_node_id")]
    node_id: Option<String>,
    reporting_modality: Option<String>,
    spatial_display_mode: Option<String>,
    feature_summary: Option<Value>,
    label: Option<String>,
    confidence: Option<f64>,
    label_confidence: Option<f64>,
    #[serde(alias = "tor_ns")]
    received_ns: Option<i64>,
    position_m: Option<Vec<f64>>,
    position_geo: Option<GeoPoint>,
    position_covariance_m2: Option<Vec<Vec<f64>>>,
    has_audio: Option<bool>,
    snippet_path: Option<String>,
    track_id: Option<String>,
    #[serde(default)]
    contributors: Vec<ContributorSummary>,
}

fn insert_when_missing(flat: &mut Map<String, Value>, key: &str, value: Value) {
    let present = flat.get(key).is_some_and(|existing| !existing.is_null());
    if !present && !value.is_null() {
        flat.insert(key.to_string(), value);
    }
}

/// Flatten a live envelope into the flat `DetectionEvent` key set. Top-level
/// keys win over nested ones; nested ones only fill gaps (both carry the same
/// record, the envelope just duplicates a subset).
pub(crate) fn flatten_detection_value(value: Value) -> Value {
    let Value::Object(mut envelope) = value else {
        return value;
    };
    let nested_detection = envelope.remove("detection");
    let nested_position = envelope.remove("position");
    let nested_provenance = envelope.remove("provenance");
    for key in LIVE_ENVELOPE_KEYS {
        envelope.remove(key);
    }
    let mut flat = envelope;

    if let Some(Value::Object(detection)) = nested_detection {
        for (key, nested_value) in detection {
            insert_when_missing(&mut flat, &key, nested_value);
        }
    }
    if let Some(Value::Object(mut position)) = nested_position {
        if let Some(local) = position.remove("local_m") {
            insert_when_missing(&mut flat, "position_m", local);
        }
        if let Some(geo) = position.remove("geo") {
            insert_when_missing(&mut flat, "position_geo", geo);
        }
    }
    if let Some(Value::Object(mut provenance)) = nested_provenance {
        if let Some(track_id) = provenance.remove("track_id") {
            insert_when_missing(&mut flat, "track_id", track_id);
        }
    }

    for (canonical, alias) in ALIASED_FIELD_PAIRS {
        let canonical_present = flat.get(canonical).is_some_and(|existing| !existing.is_null());
        if canonical_present {
            flat.remove(alias);
        } else if flat.contains_key(alias) {
            flat.remove(canonical);
        }
    }
    Value::Object(flat)
}

fn feature_string(feature_summary: Option<&Value>, key: &str) -> Option<String> {
    feature_summary
        .and_then(|features| features.get(key))
        .and_then(Value::as_str)
        .map(str::to_string)
}

impl<'de> Deserialize<'de> for Detection {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = Value::deserialize(deserializer)?;
        let wire = DetectionWire::deserialize(flatten_detection_value(raw)).map_err(D::Error::custom)?;
        let feature_summary = wire.feature_summary.as_ref();
        Ok(Self {
            event_id: wire.event_id.or(wire.id).unwrap_or_default(),
            node_id: wire.node_id,
            reporting_modality: wire.reporting_modality,
            spatial_display_mode: wire.spatial_display_mode,
            localization_range_projection_mode: feature_string(
                feature_summary,
                "localization_range_projection_mode",
            ),
            localization_range_observability: feature_summary
                .and_then(|features| features.get("localization_range_observability"))
                .and_then(Value::as_f64),
            localization_method: feature_string(feature_summary, "localization_method"),
            capability_tier: feature_string(feature_summary, "capability_tier"),
            solve_bearing: feature_summary
                .and_then(|features| features.get("localization_solve_bearing"))
                .and_then(|value| serde_json::from_value(value.clone()).ok()),
            label: wire.label,
            confidence: wire.confidence,
            label_confidence: wire.label_confidence,
            received_ns: wire.received_ns,
            position_m: wire.position_m,
            position_geo: wire.position_geo,
            position_covariance_m2: wire.position_covariance_m2,
            has_audio: wire.has_audio,
            snippet_path: wire.snippet_path,
            track_id: wire.track_id,
            contributors: wire.contributors,
        })
    }
}

/// One `GET /api/v1/detections/{id}/similar` match (most similar first).
/// `similarity` is the cosine of the stored YAMNet clip embeddings.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SimilarDetectionMatch {
    pub detection: Detection,
    pub similarity: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::LiveEvent;

    /// `DetectionEvent.model_dump(mode="json")` as both emitters nest it.
    const NESTED_DETECTION_EVENT_RECORD_JSON: &str = r#"{
            "id": "det-1",
            "event_id": "evt-1",
            "source_type": "raw_sensor",
            "source_node_id": "node-a",
            "timestamp_ns": 1700000000000000000,
            "toa_ns": 1700000000000000000,
            "tor_ns": 1700000000100000000,
            "time_quality": "gps_locked",
            "stale_ns": null,
            "report_window_start_ns": null,
            "report_window_end_ns": null,
            "reporting_modality": "localized",
            "spatial_display_mode": "localized",
            "position_m": [12.5, -3.0, 40.0],
            "position_geo": {"lat": 44.98, "lon": -93.25, "alt_m": 300.0},
            "position_covariance_m2": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]],
            "confidence": 0.71,
            "gdop": null,
            "label_id": "drone",
            "label": "Drone",
            "label_category": "aerial",
            "iff_category": "unknown",
            "label_confidence": 0.83,
            "received_level_db": -48.5,
            "track_id": "trk-9",
            "source_sensors": ["node-a:0", "node-a:1"],
            "source_observation_ids": ["obs-1"],
            "zone_ids": [],
            "reference_sensor": "node-a:0",
            "tdoa_s": {"node-a:1": 0.0002},
            "classifier_scores": {"Drone": 0.83},
            "feature_summary": {"localization_method": "gcc_phat", "capability_tier": "full_3d"},
            "review_state": "unreviewed",
            "review_label_id": null,
            "review_label": null,
            "review_label_category": null,
            "review_notes": null,
            "review_updated_ns": null,
            "promote_to_training": false,
            "training_example_kind": null,
            "retention_tier": "short",
            "snippet_path": null,
            "contributors": []
        }"#;

    fn nested_detection_event_record() -> Value {
        serde_json::from_str(NESTED_DETECTION_EVENT_RECORD_JSON).unwrap()
    }

    /// `fusion_node._process_rules_and_delivery` live payload.
    fn fusion_node_live_payload() -> Value {
        serde_json::json!({
            "event_id": "evt-1",
            "event_type": "detection",
            "source_type": "raw_sensor",
            "node_id": "node-a",
            "toa_ns": 1_700_000_000_000_000_000_i64,
            "tor_ns": 1_700_000_000_100_000_000_i64,
            "time_quality": "gps_locked",
            "stale_ns": null,
            "position": {
                "local_m": [12.5, -3.0, 40.0],
                "geo": {"lat": 44.98, "lon": -93.25, "alt_m": 300.0}
            },
            "provenance": {"source_observation_ids": ["obs-1"], "track_id": "trk-9"},
            "type": "detection",
            "detection": nested_detection_event_record(),
            "track": null,
            "server_time_ns": 1_700_000_000_200_000_000_i64
        })
    }

    /// `main._api_live_db_poll_loop` (split-process API role) live payload.
    fn api_db_poll_live_payload() -> Value {
        serde_json::json!({
            "type": "detection",
            "event_id": "evt-1",
            "event_type": "detection",
            "detection": nested_detection_event_record(),
            "track": null,
            "server_time_ns": 1_700_000_000_200_000_000_i64
        })
    }

    fn assert_fully_populated(detection: &Detection) {
        assert_eq!(detection.event_id, "evt-1");
        assert_eq!(detection.node_id.as_deref(), Some("node-a"));
        assert_eq!(detection.label.as_deref(), Some("Drone"));
        assert_eq!(detection.confidence, Some(0.71));
        assert_eq!(detection.label_confidence, Some(0.83));
        assert_eq!(detection.received_ns, Some(1_700_000_000_100_000_000));
        assert_eq!(detection.position_m.as_deref(), Some(&[12.5, -3.0, 40.0][..]));
        assert_eq!(detection.position_geo.as_ref().map(|geo| geo.lat), Some(44.98));
        assert!(detection.position_covariance_m2.is_some());
        assert_eq!(detection.track_id.as_deref(), Some("trk-9"));
        assert_eq!(detection.spatial_display_mode.as_deref(), Some("localized"));
        assert_eq!(detection.localization_method.as_deref(), Some("gcc_phat"));
        assert_eq!(detection.capability_tier.as_deref(), Some("full_3d"));
    }

    #[test]
    fn fusion_node_nested_live_detection_decodes_every_field() {
        let event: LiveEvent = serde_json::from_value(fusion_node_live_payload()).unwrap();
        let LiveEvent::Detection(detection) = event else {
            panic!("expected a detection event");
        };
        assert_fully_populated(&detection);
    }

    #[test]
    fn api_db_poll_nested_live_detection_decodes_every_field() {
        let event: LiveEvent = serde_json::from_value(api_db_poll_live_payload()).unwrap();
        let LiveEvent::Detection(detection) = event else {
            panic!("expected a detection event");
        };
        assert_fully_populated(&detection);
    }

    #[test]
    fn flat_rest_detection_still_decodes() {
        let detection: Detection = serde_json::from_value(nested_detection_event_record()).unwrap();
        assert_fully_populated(&detection);
    }

    #[test]
    fn envelope_only_fields_fill_gaps_left_by_a_sparse_nested_record() {
        let payload = serde_json::json!({
            "type": "detection",
            "event_id": "evt-2",
            "node_id": "node-b",
            "position": {"local_m": [1.0, 2.0, 3.0], "geo": null},
            "provenance": {"track_id": "trk-2"},
            "detection": {"id": "det-2", "label": "Crow", "track_id": null}
        });
        let event: LiveEvent = serde_json::from_value(payload).unwrap();
        let LiveEvent::Detection(detection) = event else {
            panic!("expected a detection event");
        };
        assert_eq!(detection.event_id, "evt-2");
        assert_eq!(detection.node_id.as_deref(), Some("node-b"));
        assert_eq!(detection.label.as_deref(), Some("Crow"));
        assert_eq!(detection.position_m.as_deref(), Some(&[1.0, 2.0, 3.0][..]));
        assert_eq!(detection.track_id.as_deref(), Some("trk-2"));
    }

    #[test]
    fn similar_detection_match_decodes_the_flat_rest_detection_payload() {
        let payload = format!(
            r#"[{{"detection": {NESTED_DETECTION_EVENT_RECORD_JSON}, "similarity": 0.87}}]"#
        );
        let matches: Vec<SimilarDetectionMatch> = serde_json::from_str(&payload).unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].detection.event_id, "evt-1");
        assert!((matches[0].similarity - 0.87).abs() < 1e-12);
    }
}
