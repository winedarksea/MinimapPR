//! Field Mode bird entities on the map — spatial states only.
//!
//! Direction only: a wedge from the reporting node (annular sector when the range
//! band is known). Estimated position: a ring plus its uncertainty ellipse. Each has
//! a label that names the bird and says which of the two it is. Birds that were only
//! heard are never drawn (they live in the tray), so an omni detection can never read
//! as "the bird is on top of that node".

use crate::event_text::location_evidence_text;
use crate::layers::birds_on_map::bird_can_be_drawn;
use crate::map::bindings::set_bird_entities;
use crate::state::entities::BirdEntity;
use crate::state::{AppState, CopItemKind, LocationEvidence};
use crate::ui::is_cop_item_selected;
use leptos::prelude::*;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::HashMap;

const EARTH_RADIUS_M: f64 = 6_371_000.0;
/// Fan length when the range is unobservable (bearing-only solve).
const DEFAULT_FAN_LENGTH_M: f64 = 150.0;
const ARC_STEP_DEG: f64 = 3.0;
const MIN_ARC_STEPS: usize = 6;
const ELLIPSE_VERTEX_COUNT: usize = 36;
/// "Just sang" highlight duration after an absorbed bout.
pub const PULSE_DURATION_MS: f64 = 1_500.0;

thread_local! {
    static PULSE_STARTED_MS_BY_ENTITY: RefCell<HashMap<String, f64>> = RefCell::new(HashMap::new());
}

/// Called from the WS handler on an `absorbed` event.
pub fn note_bird_entity_pulse(entity_id: &str) {
    let now_ms = js_sys::Date::now();
    PULSE_STARTED_MS_BY_ENTITY.with(|pulses| {
        let mut pulses = pulses.borrow_mut();
        pulses.retain(|_, started_ms| now_ms - *started_ms < PULSE_DURATION_MS);
        pulses.insert(entity_id.to_string(), now_ms);
    });
}

fn is_pulsing(entity_id: &str) -> bool {
    let now_ms = js_sys::Date::now();
    PULSE_STARTED_MS_BY_ENTITY.with(|pulses| {
        pulses
            .borrow()
            .get(entity_id)
            .is_some_and(|started_ms| now_ms - *started_ms < PULSE_DURATION_MS)
    })
}

/// Destination [lon, lat] from (lat, lon) along a compass bearing (spherical earth).
fn destination_lon_lat(lat: f64, lon: f64, bearing_deg: f64, distance_m: f64) -> [f64; 2] {
    let angular = distance_m / EARTH_RADIUS_M;
    let bearing = bearing_deg.to_radians();
    let lat1 = lat.to_radians();
    let lon1 = lon.to_radians();
    let lat2 = (lat1.sin() * angular.cos() + lat1.cos() * angular.sin() * bearing.cos()).asin();
    let lon2 = lon1
        + (bearing.sin() * angular.sin() * lat1.cos()).atan2(angular.cos() - lat1.sin() * lat2.sin());
    [lon2.to_degrees(), lat2.to_degrees()]
}

fn arc(lat: f64, lon: f64, from_deg: f64, to_deg: f64, radius_m: f64) -> Vec<[f64; 2]> {
    let steps = (((to_deg - from_deg) / ARC_STEP_DEG).ceil() as usize).max(MIN_ARC_STEPS);
    (0..=steps)
        .map(|index| {
            let angle = from_deg + (to_deg - from_deg) * index as f64 / steps as f64;
            destination_lon_lat(lat, lon, angle, radius_m)
        })
        .collect()
}

/// Fan polygon ring; an annular sector when a range band is known.
pub fn bearing_fan_ring(
    lat: f64,
    lon: f64,
    bearing_deg: f64,
    half_width_deg: f64,
    range_min_m: Option<f64>,
    range_max_m: Option<f64>,
) -> Vec<[f64; 2]> {
    let from_deg = bearing_deg - half_width_deg;
    let to_deg = bearing_deg + half_width_deg;
    let outer_m = range_max_m.filter(|r| *r > 0.0).unwrap_or(DEFAULT_FAN_LENGTH_M);
    let mut ring = Vec::new();
    match range_min_m.filter(|r| *r > 0.0 && *r < outer_m) {
        Some(inner_m) => {
            ring.extend(arc(lat, lon, from_deg, to_deg, outer_m));
            let mut inner = arc(lat, lon, from_deg, to_deg, inner_m);
            inner.reverse();
            ring.extend(inner);
        }
        None => {
            ring.push([lon, lat]);
            ring.extend(arc(lat, lon, from_deg, to_deg, outer_m));
        }
    }
    if let Some(first) = ring.first().copied() {
        ring.push(first);
    }
    ring
}

/// Ellipse ring around (lat, lon); orientation is the major axis' compass bearing.
pub fn ellipse_ring(lat: f64, lon: f64, semi_major_m: f64, semi_minor_m: f64, orientation_deg: f64) -> Vec<[f64; 2]> {
    let mut ring: Vec<[f64; 2]> = (0..ELLIPSE_VERTEX_COUNT)
        .map(|index| {
            let t = std::f64::consts::TAU * index as f64 / ELLIPSE_VERTEX_COUNT as f64;
            let along = semi_major_m * t.cos();
            let across = semi_minor_m * t.sin();
            let distance_m = along.hypot(across);
            let angle_deg = orientation_deg + across.atan2(along).to_degrees();
            destination_lon_lat(lat, lon, angle_deg, distance_m)
        })
        .collect();
    if let Some(first) = ring.first().copied() {
        ring.push(first);
    }
    ring
}

/// The name of the shape for the map's styles and labels.
fn shape_name(evidence: LocationEvidence) -> &'static str {
    if evidence == LocationEvidence::Located { "position" } else { "direction" }
}

fn area_feature(bird: &BirdEntity) -> Option<Value> {
    let evidence = bird.location_evidence();
    let (ring, distance_unknown) = match evidence {
        LocationEvidence::DirectionOnly => {
            let bearing = bird.bearing.as_ref()?;
            let origin = bearing.origin_geo.as_ref()?;
            let ring = bearing_fan_ring(
                origin.lat,
                origin.lon,
                bearing.bearing_deg,
                bearing.half_width_deg,
                bearing.range_min_m,
                bearing.range_max_m,
            );
            (ring, bearing.range_max_m.is_none_or(|range_m| range_m <= 0.0))
        }
        LocationEvidence::Located => {
            let geo = bird.position_geo.as_ref()?;
            let ellipse = bird.uncertainty_ellipse.as_ref()?;
            let ring =
                ellipse_ring(geo.lat, geo.lon, ellipse.semi_major_m, ellipse.semi_minor_m, ellipse.orientation_deg);
            (ring, false)
        }
        LocationEvidence::HeardOnly | LocationEvidence::Unknown => return None,
    };
    Some(json!({
        "type": "Feature",
        "properties": { "id": bird.id, "shape": shape_name(evidence), "distance_unknown": distance_unknown },
        "geometry": { "type": "Polygon", "coordinates": [ring] },
    }))
}

fn point_feature(bird: &BirdEntity, is_pulsing: bool) -> Option<Value> {
    if bird.location_evidence() != LocationEvidence::Located {
        return None;
    }
    let geo = bird.position_geo.as_ref()?;
    Some(json!({
        "type": "Feature",
        "properties": { "id": bird.id, "shape": "position", "pulse": is_pulsing },
        "geometry": { "type": "Point", "coordinates": [geo.lon, geo.lat] },
    }))
}

/// One label per bird. A direction's label sits at the wedge's origin, the only place
/// that is known; birds heard from the same origin are stacked above it.
fn bird_labels(birds: &[&BirdEntity], is_selected: impl Fn(&str) -> bool) -> Vec<Value> {
    let mut labels_by_origin: HashMap<String, usize> = HashMap::new();
    let label = |bird: &&BirdEntity| {
        let evidence = bird.location_evidence();
        let (geo, stack_index) = if evidence == LocationEvidence::Located {
            (bird.position_geo.as_ref()?, 0)
        } else {
            let geo = bird.bearing.as_ref()?.origin_geo.as_ref()?;
            let stacked = labels_by_origin.entry(format!("{},{}", geo.lat, geo.lon)).or_default();
            *stacked += 1;
            (geo, *stacked - 1)
        };
        Some(json!({
            "id": bird.id, "lat": geo.lat, "lon": geo.lon, "shape": shape_name(evidence), "stack_index": stack_index,
            "name": bird.species_top_label, "evidence": location_evidence_text(evidence), "selected": is_selected(&bird.id),
        }))
    };
    birds.iter().filter_map(label).collect()
}

fn map_drawing(birds: &[BirdEntity], is_pulsing: impl Fn(&str) -> bool, is_selected: impl Fn(&str) -> bool) -> Value {
    let mut drawn: Vec<&BirdEntity> = birds.iter().filter(|bird| bird_can_be_drawn(bird)).collect();
    // The feed is ordered by the newest call; in that order the labels would change places.
    drawn.sort_by(|a, b| (a.first_heard_ns, &a.id).cmp(&(b.first_heard_ns, &b.id)));
    json!({
        "areas": drawn.iter().filter_map(|bird| area_feature(bird)).collect::<Vec<_>>(),
        "points": drawn.iter().filter_map(|bird| point_feature(bird, is_pulsing(&bird.id))).collect::<Vec<_>>(),
        "labels": bird_labels(&drawn, is_selected),
    })
}

pub fn mount(state: &AppState) {
    let (birds, enabled, map_layers) = (state.bird_entities, state.bird_entities_enabled, state.map_layers);
    let selected_cop_item = state.selected_cop_item;
    // A memo, so that a poll without news does not redraw the layer.
    let drawing = Memo::new(move |_| {
        let is_shown = enabled.get() && map_layers.with(|layers| layers.bird_entities);
        selected_cop_item.with(|selection| {
            let is_selected = |id: &str| is_cop_item_selected(selection, CopItemKind::Bird, id);
            birds.with(|birds| map_drawing(if is_shown { birds } else { &[] }, is_pulsing, is_selected))
        })
    });
    Effect::new(move |_| drawing.with(|drawing| set_bird_entities(&drawing.to_string())));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fan_without_range_starts_and_ends_at_origin() {
        let ring = bearing_fan_ring(37.0, -122.0, 90.0, 10.0, None, None);
        assert_eq!(ring.first(), Some(&[-122.0, 37.0]));
        assert_eq!(ring.first(), ring.last());
        // Points head east of the origin.
        assert!(ring[1][0] > -122.0);
    }

    #[test]
    fn annular_fan_is_closed_and_ellipse_has_major_axis_north() {
        let ring = bearing_fan_ring(37.0, -122.0, 0.0, 10.0, Some(20.0), Some(60.0));
        assert_eq!(ring.first(), ring.last());
        let ellipse = ellipse_ring(37.0, -122.0, 30.0, 5.0, 0.0);
        let north_extent = ellipse.iter().map(|p| p[1]).fold(f64::MIN, f64::max) - 37.0;
        let east_extent = ellipse.iter().map(|p| p[0]).fold(f64::MIN, f64::max) + 122.0;
        assert!(north_extent > east_extent);
    }

    use crate::layers::birds_on_map::test_birds::robin;

    fn count(drawing: &Value, part: &str) -> usize {
        drawing[part].as_array().unwrap().len()
    }

    #[test]
    fn a_direction_is_never_a_point_even_with_a_projected_position() {
        // The test bird has a position in every state.
        let drawing = map_drawing(&[robin("direction_known")], |_| false, |_| false);
        assert_eq!((count(&drawing, "areas"), count(&drawing, "points")), (1, 0));
        assert_eq!(drawing["areas"][0]["properties"]["distance_unknown"], true);
        let label = &drawing["labels"][0];
        assert_eq!((label["lat"].as_f64(), label["evidence"].as_str()), (Some(40.001), Some("Direction only")));
    }

    #[test]
    fn a_position_is_a_ring_with_its_area_and_a_heard_bird_is_nothing() {
        let drawing = map_drawing(&[robin("pinpointed")], |_| false, |id| id == "bird-robin");
        assert_eq!((count(&drawing, "areas"), count(&drawing, "points")), (1, 1));
        assert_eq!(drawing["labels"][0]["evidence"], "Estimated position");
        assert_eq!(drawing["labels"][0]["selected"], true);
        let heard = map_drawing(&[robin("heard_nearby")], |_| false, |_| false);
        assert_eq!((count(&heard, "areas"), count(&heard, "points"), count(&heard, "labels")), (0, 0, 0));
    }

    #[test]
    fn birds_heard_from_one_node_have_separate_labels_in_a_stable_order() {
        let mut wren = robin("direction_known");
        (wren.id, wren.first_heard_ns, wren.last_heard_ns) = ("bird-wren".into(), 5, 99);
        let drawing = map_drawing(&[wren, robin("direction_known")], |_| false, |_| false);
        let places: Vec<_> = drawing["labels"].as_array().unwrap().iter()
            .map(|label| (label["id"].as_str().unwrap(), label["stack_index"].as_u64().unwrap()))
            .collect();
        assert_eq!(places, [("bird-robin", 0), ("bird-wren", 1)]);
    }
}
