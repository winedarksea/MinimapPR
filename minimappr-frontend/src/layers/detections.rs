//! Raw calls on the map: a ring where a call was located, a wedge where only its
//! direction is known. A call that was only heard has no place; the list has it.

use crate::layers::bird_entities::bearing_fan_ring;
use crate::layers::birds_on_map::{birds_on_map, own_location_evidence, BirdsOnMap};
use crate::map::bindings::{json_value_to_js, set_detection_layer_data};
use crate::state::{AppState, Detection, GeoPoint, LocationEvidence, NodeStatus, Track};
use leptos::prelude::*;
use serde_json::{json, Value};

const DEFAULT_BEARING_HALF_ANGLE_DEG: f64 = 15.0;
/// Length of a wedge whose distance is unknown; `cop_highlight` marks the same one.
pub const UNKNOWN_DISTANCE_WEDGE_LENGTH_M: f64 = 500.0;

fn bearing_degrees_between_points(source: &GeoPoint, target: &GeoPoint) -> f64 {
    let (source_lat, target_lat) = (source.lat.to_radians(), target.lat.to_radians());
    let delta_lon = (target.lon - source.lon).to_radians();
    let y = delta_lon.sin() * target_lat.cos();
    let x = source_lat.cos() * target_lat.sin() - source_lat.sin() * target_lat.cos() * delta_lon.cos();
    y.atan2(x).to_degrees().rem_euclid(360.0)
}

/// Half angle for a detection without a stored solve bearing (Python-ingest
/// path, rows stored before the bearing was): a guess from range observability.
fn legacy_bearing_half_angle_degrees(detection: &Detection) -> f64 {
    detection
        .localization_range_observability
        .map(|observability| {
            let clamped = observability.clamp(0.0, 1.0);
            30.0 - (clamped * 20.0)
        })
        .unwrap_or(DEFAULT_BEARING_HALF_ANGLE_DEG)
        .clamp(5.0, 45.0)
}

#[derive(Debug, PartialEq)]
struct DirectionWedge {
    origin: GeoPoint,
    bearing_deg: f64,
    half_angle_deg: f64,
    measured_range_m: Option<f64>,
}

/// The stored solve bearing (origin = contributing-sensor centroid, width from the
/// covariance), else from the reporting node toward the placeholder position. That
/// position gives the angle only; its distance is an assumption.
fn direction_wedge(call: &Detection, nodes: &[NodeStatus]) -> Option<DirectionWedge> {
    let stored = call
        .solve_bearing
        .as_ref()
        .and_then(|bearing| Some((bearing, bearing.origin_geo.clone()?)));
    if let Some((bearing, origin)) = stored {
        return Some(DirectionWedge {
            origin,
            bearing_deg: bearing.bearing_deg,
            half_angle_deg: bearing.half_width_deg,
            measured_range_m: bearing.range_max_m.filter(|range_m| bearing.range_observable && *range_m > 0.0),
        });
    }
    if call.position_is_carried_over_from_track {
        return None;
    }
    let node_id = call.node_id.as_deref()?;
    let origin = nodes.iter().find(|node| node.node_id == node_id)?.position_geo.clone()?;
    Some(DirectionWedge {
        bearing_deg: bearing_degrees_between_points(&origin, call.position_geo.as_ref()?),
        half_angle_deg: legacy_bearing_half_angle_degrees(call),
        measured_range_m: None,
        origin,
    })
}

fn call_feature(call: &Detection, nodes: &[NodeStatus]) -> Option<Value> {
    let evidence = own_location_evidence(call);
    let (geometry, distance_unknown) = match evidence {
        LocationEvidence::Located => {
            let geo = call.position_geo.as_ref()?;
            (json!({ "type": "Point", "coordinates": [geo.lon, geo.lat] }), false)
        }
        LocationEvidence::DirectionOnly => {
            let wedge = direction_wedge(call, nodes)?;
            let length_m = wedge.measured_range_m.or(Some(UNKNOWN_DISTANCE_WEDGE_LENGTH_M));
            let (origin, half_angle_deg) = (&wedge.origin, wedge.half_angle_deg);
            let ring = bearing_fan_ring(origin.lat, origin.lon, wedge.bearing_deg, half_angle_deg, None, length_m);
            (json!({ "type": "Polygon", "coordinates": [ring] }), wedge.measured_range_m.is_none())
        }
        LocationEvidence::HeardOnly | LocationEvidence::Unknown => return None,
    };
    Some(json!({
        "type": "Feature",
        "properties": { "id": call.event_id, "label": call.label, "distance_unknown": distance_unknown },
        "geometry": geometry,
    }))
}

/// A track stands for its calls while the track layer can show it. A track that left
/// the feed takes its calls along: they are its past, not things that are there now.
fn track_stands_in_for_call(call: &Detection, tracks_are_shown: bool, tracks: &[Track]) -> bool {
    let Some(track_id) = call.track_id.as_deref().filter(|_| tracks_are_shown) else {
        return false;
    };
    tracks
        .iter()
        .find(|track| track.track_id == track_id)
        .is_none_or(|track| track.position_geo.is_some())
}

fn calls_to_draw(
    calls: impl IntoIterator<Item = Detection>,
    birds: &BirdsOnMap,
    tracks_are_shown: bool,
    tracks: &[Track],
    nodes: &[NodeStatus],
) -> Vec<Value> {
    calls
        .into_iter()
        .filter(|call| !birds.stand_in_for_call(call) && !track_stands_in_for_call(call, tracks_are_shown, tracks))
        .filter_map(|call| call_feature(&call, nodes))
        .collect()
}

pub fn mount(state: &AppState) {
    let (detections, nodes, tracks, map_layers) = (state.detections, state.nodes, state.tracks, state.map_layers);
    let birds = birds_on_map(state);
    // A memo, so that a poll without news does not redraw the layer.
    let collection = Memo::new(move |_| {
        let (calls_are_shown, tracks_are_shown) = map_layers.with(|layers| (layers.detections, layers.tracks));
        let features = if calls_are_shown {
            birds.with(|birds| tracks.with(|tracks| nodes.with(|nodes| {
                calls_to_draw(detections.get(), birds, tracks_are_shown, tracks, nodes)
            })))
        } else {
            vec![]
        };
        json!({ "type": "FeatureCollection", "features": features })
    });
    Effect::new(move |_| collection.with(|collection| set_detection_layer_data(&json_value_to_js(collection))));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::LocationEvidence;

    fn nodes() -> Vec<NodeStatus> {
        serde_json::from_str(include_str!("../../tests/ux/fixtures/nodes.json")).unwrap()
    }

    fn scene_calls() -> Vec<Detection> {
        serde_json::from_str(include_str!("../../tests/ux/fixtures/detections.json")).unwrap()
    }

    fn call(id: &str) -> Detection {
        scene_calls().into_iter().find(|call| call.event_id == id).unwrap()
    }

    fn drawn_ids(calls: Vec<Detection>, tracks_are_shown: bool, tracks: &[Track]) -> Vec<String> {
        calls_to_draw(calls, &BirdsOnMap::default(), tracks_are_shown, tracks, &nodes())
            .iter()
            .map(|feature| feature["properties"]["id"].as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn only_a_located_call_is_a_point() {
        assert_eq!(drawn_ids(scene_calls(), true, &[]), ["call-0", "call-2", "call-3"]);
        assert_eq!(call_feature(&call("call-0"), &nodes()).unwrap()["geometry"]["type"], "Point");
        let jay = call_feature(&call("call-3"), &nodes()).unwrap();
        assert_eq!(jay["geometry"]["type"], "Polygon");
        assert_eq!(jay["properties"]["distance_unknown"], true);
    }

    #[test]
    fn an_assumed_distance_is_a_wedge_even_when_displayed_as_localized() {
        let mut projected = call("call-0");
        projected.localization_range_projection_mode = Some("range_bearing_projected".into());
        projected.solve_bearing = None;
        assert_eq!(projected.location_evidence(), LocationEvidence::DirectionOnly);
        assert_eq!(call_feature(&projected, &nodes()).unwrap()["geometry"]["type"], "Polygon");
        projected.node_id = None;
        assert_eq!(call_feature(&projected, &nodes()), None);
    }

    #[test]
    fn a_call_placed_at_its_tracks_position_is_not_a_located_call() {
        let mut carried_over = call("call-0");
        carried_over.position_is_carried_over_from_track = true;
        carried_over.solve_bearing = None;
        assert_eq!(call_feature(&carried_over, &nodes()), None);
        carried_over.solve_bearing = call("call-3").solve_bearing;
        assert_eq!(call_feature(&carried_over, &nodes()).unwrap()["geometry"]["type"], "Polygon");
    }

    #[test]
    fn a_stored_bearing_sets_the_origin_direction_and_width() {
        let jay = call("call-3");
        let bearing = jay.solve_bearing.clone().unwrap();
        let wedge = direction_wedge(&jay, &nodes()).unwrap();
        assert_eq!(Some(wedge.origin), bearing.origin_geo);
        assert_eq!((wedge.bearing_deg, wedge.half_angle_deg), (bearing.bearing_deg, bearing.half_width_deg));
        assert_eq!(wedge.measured_range_m, None);
    }

    #[test]
    fn without_a_stored_bearing_the_wedge_starts_at_the_reporting_node() {
        let mut jay = call("call-3");
        jay.solve_bearing = None;
        jay.localization_range_observability = Some(0.0);
        let node_id = jay.node_id.clone().unwrap();
        let node_geo = nodes().into_iter().find(|node| node.node_id == node_id).unwrap().position_geo.unwrap();
        jay.position_geo = Some(GeoPoint { lat: node_geo.lat + 0.001, ..node_geo.clone() });
        let wedge = direction_wedge(&jay, &nodes()).unwrap();
        assert_eq!(wedge.origin, node_geo);
        assert!(wedge.bearing_deg.abs() < 1e-6);
        assert_eq!(wedge.half_angle_deg, 30.0);
    }

    #[test]
    fn a_call_is_left_to_its_track_only_while_the_track_can_be_drawn() {
        let mut tracked = call("call-0");
        tracked.track_id = Some("t".into());
        let track = |geo: Value| -> Vec<Track> {
            vec![serde_json::from_value(json!({ "id": "t", "position_geo": geo })).unwrap()]
        };
        let placed = track(json!({ "lat": 40.0, "lon": -88.0, "alt_m": null }));
        assert!(drawn_ids(vec![tracked.clone()], true, &placed).is_empty());
        assert_eq!(drawn_ids(vec![tracked.clone()], false, &placed), ["call-0"]);
        assert_eq!(drawn_ids(vec![tracked.clone()], true, &track(Value::Null)), ["call-0"]);
        assert!(drawn_ids(vec![tracked], true, &[]).is_empty());
    }
}
