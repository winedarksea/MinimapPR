//! Marks the hovered, else the selected item on the map, in a layer of its own:
//! calls and birds are GeoJSON features and have no element to style.
//!
//! It claims no more than the evidence: a ring at a measured position, the sector
//! and its origin for a direction, and the node for a call that was only heard.

use crate::layers::bird_entities::bearing_fan_ring;
use crate::layers::detections::UNKNOWN_DISTANCE_WEDGE_LENGTH_M;
use crate::map::bindings::set_cop_highlight;
use crate::state::selection::CopRecordFeeds;
use crate::state::{AppState, BirdEntity, CopRecord, CopSelection, Detection, GeoPoint, LocationEvidence, NodeStatus};
use leptos::prelude::*;
use serde_json::{json, Value};

#[derive(Clone, Debug, PartialEq)]
enum HighlightShape {
    Place { lat: f64, lon: f64 },
    Direction { origin_lat: f64, origin_lon: f64, outline: Vec<[f64; 2]> },
}

fn place(geo: &GeoPoint) -> HighlightShape {
    HighlightShape::Place { lat: geo.lat, lon: geo.lon }
}

fn node_position(nodes: &[NodeStatus], node_id: Option<&str>) -> Option<GeoPoint> {
    let node_id = node_id?;
    nodes.iter().find(|node| node.node_id == node_id)?.position_geo.clone()
}

/// Where the map should look for a call: its measured position, else the node
/// or array that heard it, never the assumed point along a bearing.
pub fn detection_map_anchor(detection: &Detection, nodes: &[NodeStatus]) -> Option<(f64, f64)> {
    let heard_at = || node_position(nodes, detection.node_id.as_deref());
    let anchor = match detection.location_evidence() {
        LocationEvidence::Located => detection.position_geo.clone(),
        LocationEvidence::DirectionOnly => {
            detection.solve_bearing.as_ref().and_then(|bearing| bearing.origin_geo.clone()).or_else(heard_at)
        }
        LocationEvidence::HeardOnly => heard_at(),
        LocationEvidence::Unknown => None,
    };
    anchor.map(|geo| (geo.lat, geo.lon))
}

fn detection_shape(detection: &Detection, nodes: &[NodeStatus]) -> Option<HighlightShape> {
    let (lat, lon) = detection_map_anchor(detection, nodes)?;
    let bearing = detection
        .solve_bearing
        .as_ref()
        .filter(|bearing| detection.location_evidence() == LocationEvidence::DirectionOnly && bearing.origin_geo.is_some());
    Some(match bearing {
        Some(bearing) => HighlightShape::Direction {
            origin_lat: lat,
            origin_lon: lon,
            outline: bearing_fan_ring(
                lat,
                lon,
                bearing.bearing_deg,
                bearing.half_width_deg,
                None,
                bearing.range_max_m.filter(|_| bearing.range_observable).or(Some(UNKNOWN_DISTANCE_WEDGE_LENGTH_M)),
            ),
        },
        None => HighlightShape::Place { lat, lon },
    })
}

fn bird_shape(bird: &BirdEntity, nodes: &[NodeStatus]) -> Option<HighlightShape> {
    match bird.location_evidence() {
        LocationEvidence::Located => bird.position_geo.as_ref().map(place),
        LocationEvidence::DirectionOnly => {
            let bearing = bird.bearing.as_ref()?;
            let origin = bearing.origin_geo.as_ref()?;
            Some(HighlightShape::Direction {
                origin_lat: origin.lat,
                origin_lon: origin.lon,
                outline: bearing_fan_ring(
                    origin.lat, origin.lon, bearing.bearing_deg, bearing.half_width_deg, bearing.range_min_m, bearing.range_max_m,
                ),
            })
        }
        LocationEvidence::HeardOnly => node_position(nodes, bird.reporting_node_id.as_deref()).as_ref().map(place),
        LocationEvidence::Unknown => None,
    }
}

fn record_shape(record: &CopRecord, feeds: &CopRecordFeeds) -> Option<HighlightShape> {
    match record {
        CopRecord::Detection(detection) => feeds.nodes.with(|nodes| detection_shape(detection, nodes)),
        CopRecord::Bird(bird) => feeds.nodes.with(|nodes| bird_shape(bird, nodes)),
        // The map draws every track with a position as a marker; this rings the marker.
        CopRecord::Track(track) => track.position_geo.as_ref().map(place),
        CopRecord::Node(node) => node.position_geo.as_ref().map(place),
        // An alert is where its call was, or its track is.
        CopRecord::Alert(alert) => {
            let call = alert.detection_id.as_deref().and_then(|id| {
                feeds.detections.with(|calls| calls.iter().find(|call| call.event_id == id).cloned())
            });
            let call_shape = call.and_then(|call| feeds.nodes.with(|nodes| detection_shape(&call, nodes)));
            call_shape.or_else(|| {
                let id = alert.track_id.as_deref()?;
                feeds.tracks.with(|tracks| tracks.iter().find(|track| track.track_id == id)?.position_geo.as_ref().map(place))
            })
        }
        // A zone is an area; its own layer shows it.
        CopRecord::Zone(_) => None,
    }
}

fn highlight_feature_collection(item: Option<(&str, HighlightShape)>) -> Value {
    let feature = |id: &str, geometry: Value| json!({"type": "Feature", "properties": {"id": id}, "geometry": geometry});
    let point = |lat: f64, lon: f64| json!({"type": "Point", "coordinates": [lon, lat]});
    let features = match item {
        None => vec![],
        Some((id, HighlightShape::Place { lat, lon })) => vec![feature(id, point(lat, lon))],
        Some((id, HighlightShape::Direction { origin_lat, origin_lon, outline })) => vec![
            feature(id, point(origin_lat, origin_lon)),
            feature(id, json!({"type": "LineString", "coordinates": outline})),
        ],
    };
    json!({"type": "FeatureCollection", "features": features})
}

/// The highlighted item with its newest record, else the last known one of a
/// selection that left the feeds.
pub(super) fn highlighted_record(state: &AppState, feeds: &CopRecordFeeds) -> Option<(CopSelection, CopRecord)> {
    let highlighted = state.highlighted_cop_item()?;
    let last_known_record = || {
        let selected = state.selected_item.get()?;
        (selected.selection == highlighted).then_some(selected.record).flatten()
    };
    let record = feeds.find(&highlighted).or_else(last_known_record)?;
    Some((highlighted, record))
}

pub(super) fn record_feeds(state: &AppState) -> CopRecordFeeds {
    CopRecordFeeds {
        tracks: state.tracks,
        detections: state.detections,
        alerts: state.alerts,
        nodes: state.nodes,
        zones: state.zones,
        bird_entities: state.bird_entities,
    }
}

pub fn mount(state: &AppState) {
    let theme = state.theme;
    let state = state.clone();
    let feeds = record_feeds(&state);
    // A memo, so that a poll without news does not redraw the layer.
    let highlight = Memo::new(move |_| {
        let item = highlighted_record(&state, &feeds)
            .and_then(|(highlighted, record)| Some((highlighted.id, record_shape(&record, &feeds)?)));
        highlight_feature_collection(item.as_ref().map(|(id, shape)| (id.as_str(), shape.clone()))).to_string()
    });
    Effect::new(move |_| {
        // The layer takes its colour from the theme.
        theme.track();
        set_cop_highlight(&highlight.get());
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nodes() -> Vec<NodeStatus> {
        serde_json::from_str(include_str!("../../tests/ux/fixtures/nodes.json")).unwrap()
    }

    fn call(id: &str) -> Detection {
        let calls: Vec<Detection> =
            serde_json::from_str(include_str!("../../tests/ux/fixtures/detections.json")).unwrap();
        calls.into_iter().find(|call| call.event_id == id).unwrap()
    }

    #[test]
    fn a_located_call_is_marked_where_it_was() {
        let shape = detection_shape(&call("call-0"), &nodes());
        assert_eq!(shape, Some(HighlightShape::Place { lat: 40.0001619, lon: -87.9997182 }));
    }

    #[test]
    fn a_bearing_is_marked_from_its_origin_and_never_at_the_assumed_point() {
        let jay = call("call-3");
        let Some(HighlightShape::Direction { origin_lat, origin_lon, outline }) = detection_shape(&jay, &nodes()) else {
            panic!("expected a direction");
        };
        assert_eq!((origin_lat, origin_lon), (40.0003597, -87.998239));
        assert_eq!(outline.first(), outline.last());
        assert_eq!(detection_map_anchor(&jay, &nodes()), Some((origin_lat, origin_lon)));
    }

    #[test]
    fn an_assumed_distance_shown_as_localized_is_marked_at_the_node() {
        let mut projected = call("call-0");
        projected.localization_range_projection_mode = Some("range_bearing_projected".into());
        let creek = node_position(&nodes(), Some("creek")).unwrap();
        assert_eq!(detection_shape(&projected, &nodes()), Some(place(&creek)));
    }

    #[test]
    fn a_heard_call_is_marked_at_its_node_and_unknown_evidence_nowhere() {
        let orchard = node_position(&nodes(), Some("orchard")).unwrap();
        assert_eq!(detection_shape(&call("call-1"), &nodes()), Some(place(&orchard)));
        assert_eq!(detection_shape(&call("call-1"), &[]), None);
        let mut unknown = call("call-0");
        unknown.spatial_display_mode = Some("new mode".into());
        assert_eq!(detection_shape(&unknown, &nodes()), None);
    }
}
