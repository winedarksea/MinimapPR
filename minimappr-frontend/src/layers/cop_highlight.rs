//! Marks the hovered, else the selected item on the map, in a layer of its own:
//! calls and birds are GeoJSON features and have no element to style.
//!
//! It claims no more than the evidence, in the shapes of the legend: a ring at a
//! measured position, a wedge (open while the distance is unknown) and no ring for a
//! direction, and the node for a call that was only heard.

use crate::layers::bird_entities::direction_ring;
use crate::layers::birds_on_map::own_location_evidence;
use crate::layers::detections::direction_wedge;
use crate::map::bindings::set_cop_highlight;
use crate::state::selection::CopRecordFeeds;
use crate::state::{AppState, BirdEntity, CopRecord, CopSelection, Detection, GeoPoint, LocationEvidence, NodeStatus};
use leptos::prelude::*;
use serde_json::{json, Value};

#[derive(Clone, Debug, PartialEq)]
enum HighlightShape {
    Place { lat: f64, lon: f64 },
    Direction { outline: Vec<[f64; 2]> },
}

/// Both sides from the origin; the far end only if it was measured, since a line
/// there would read as a distance.
fn direction(ring: Vec<[f64; 2]>, distance_is_unknown: bool) -> HighlightShape {
    let outline = match ring.as_slice() {
        [origin, first_corner, .., last_corner, _closing] if distance_is_unknown => {
            vec![*first_corner, *origin, *last_corner]
        }
        _ => ring,
    };
    HighlightShape::Direction { outline }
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

/// The same for a bird: its measured position, else the node that heard it.
pub fn bird_map_anchor(bird: &BirdEntity, nodes: &[NodeStatus]) -> Option<(f64, f64)> {
    let anchor = match bird.location_evidence() {
        LocationEvidence::Located => bird.position_geo.clone(),
        LocationEvidence::DirectionOnly => {
            let origin_node_id = bird.bearing.as_ref().map(|bearing| bearing.origin_node_id.as_str());
            node_position(nodes, origin_node_id.or(bird.reporting_node_id.as_deref()))
        }
        LocationEvidence::HeardOnly => node_position(nodes, bird.reporting_node_id.as_deref()),
        LocationEvidence::Unknown => None,
    };
    anchor.map(|geo| (geo.lat, geo.lon))
}

fn detection_shape(detection: &Detection, nodes: &[NodeStatus]) -> Option<HighlightShape> {
    if own_location_evidence(detection) == LocationEvidence::DirectionOnly {
        if let Some(wedge) = direction_wedge(detection, nodes) {
            return Some(direction(wedge.ring(), wedge.distance_is_unknown()));
        }
    }
    let (lat, lon) = detection_map_anchor(detection, nodes)?;
    Some(HighlightShape::Place { lat, lon })
}

fn bird_shape(bird: &BirdEntity, nodes: &[NodeStatus]) -> Option<HighlightShape> {
    match bird.location_evidence() {
        LocationEvidence::Located => bird.position_geo.as_ref().map(place),
        LocationEvidence::DirectionOnly => {
            direction_ring(bird).map(|(ring, distance_is_unknown)| direction(ring, distance_is_unknown))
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
        Some((id, HighlightShape::Direction { outline })) => {
            vec![feature(id, json!({"type": "LineString", "coordinates": outline}))]
        }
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
    use crate::layers::birds_on_map::test_birds::robin;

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
        let Some(HighlightShape::Direction { outline }) = detection_shape(&jay, &nodes()) else {
            panic!("expected a direction");
        };
        // Two sides that meet at the origin; its distance is unknown, so nothing joins their ends.
        assert_eq!((outline.len(), outline[1]), (3, [-87.998239, 40.0003597]));
        assert_eq!(detection_map_anchor(&jay, &nodes()), Some((40.0003597, -87.998239)));
    }

    #[test]
    fn a_birds_direction_has_a_far_end_only_when_it_was_measured() {
        let outline_of = |bird: &BirdEntity| match bird_shape(bird, &nodes()) {
            Some(HighlightShape::Direction { outline }) => outline,
            other => panic!("expected a direction, not {other:?}"),
        };
        let mut bird = robin("direction_known");
        assert_eq!(outline_of(&bird).len(), 3);
        bird.bearing.as_mut().unwrap().range_min_m = Some(30.0);
        assert_eq!(outline_of(&bird)[1], [-88.0, 40.001], "a nearest distance alone moves nothing");
        bird.bearing.as_mut().unwrap().range_max_m = Some(80.0);
        let outline = outline_of(&bird);
        assert!(outline.len() > 3);
        assert_eq!(outline.first(), outline.last());
    }

    #[test]
    fn an_assumed_distance_shown_as_localized_is_marked_as_a_direction() {
        let mut projected = call("call-0");
        projected.localization_range_projection_mode = Some("range_bearing_projected".into());
        assert!(matches!(detection_shape(&projected, &nodes()), Some(HighlightShape::Direction { .. })));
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
