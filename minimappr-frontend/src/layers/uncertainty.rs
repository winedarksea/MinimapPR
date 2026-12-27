//! The uncertainty area of the highlighted call or track. Only for a measured
//! position: an ellipse around a node or an assumed point would claim a place.
//! Birds have theirs in the bird layer.

use crate::layers::birds_on_map::own_location_evidence;
use crate::layers::cop_highlight::{highlighted_record, record_feeds};
use crate::map::bindings::{clear_cop_highlight, clear_cop_uncertainty, highlight_cop_item, set_cop_uncertainty};
use crate::state::{AppState, CopRecord, GeoPoint, LocationEvidence};
use leptos::prelude::*;
use wasm_bindgen::JsValue;

#[derive(Clone, Debug, PartialEq)]
struct UncertaintyArea {
    center: GeoPoint,
    covariance_m2: Vec<Vec<f64>>,
}

fn uncertainty_area(record: &CopRecord) -> Option<UncertaintyArea> {
    let (evidence, center, covariance_m2) = match record {
        CopRecord::Track(track) => (track.location_evidence(), &track.position_geo, &track.position_covariance_m2),
        CopRecord::Detection(call) => (own_location_evidence(call), &call.position_geo, &call.position_covariance_m2),
        CopRecord::Alert(_) | CopRecord::Node(_) | CopRecord::Zone(_) | CopRecord::Bird(_) => return None,
    };
    if evidence != LocationEvidence::Located {
        return None;
    }
    Some(UncertaintyArea { center: center.clone()?, covariance_m2: covariance_m2.clone()? })
}

pub fn mount(state: &AppState) {
    let state = state.clone();
    let feeds = record_feeds(&state);
    let area_state = state.clone();
    let area = Memo::new(move |_| {
        let (highlighted, record) = highlighted_record(&area_state, &feeds)?;
        Some((highlighted, uncertainty_area(&record)?))
    });
    Effect::new(move |_| match area.get() {
        Some((item, area)) => {
            let covariance = serde_wasm_bindgen::to_value(&area.covariance_m2).unwrap_or(JsValue::NULL);
            set_cop_uncertainty(item.kind.as_js_kind(), &item.id, area.center.lat, area.center.lon, &covariance);
        }
        None => clear_cop_uncertainty(),
    });
    // Raises the item's marker above its neighbours.
    Effect::new(move |_| match state.highlighted_cop_item() {
        Some(item) => highlight_cop_item(item.kind.as_js_kind(), &item.id),
        None => clear_cop_highlight(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::Detection;

    #[test]
    fn only_a_measured_position_has_an_area() {
        let area = |mode: &str| {
            let call: Detection = serde_json::from_value(serde_json::json!({
                "id": "a", "spatial_display_mode": mode, "position_geo": {"lat": 40.0, "lon": -88.0, "alt_m": null},
                "position_covariance_m2": [[4.0, 0.0], [0.0, 4.0]],
            }))
            .unwrap();
            uncertainty_area(&CopRecord::Detection(call))
        };
        assert!(area("localized").is_some());
        assert_eq!(area("bearing_only"), None);
        assert_eq!(area("node_only"), None);
    }
}
