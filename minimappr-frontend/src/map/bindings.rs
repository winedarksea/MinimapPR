use wasm_bindgen::prelude::*;

/// GeoJSON / layer specs cross to the interop as JSON text (it `JSON.parse`s
/// strings). `serde_wasm_bindgen::to_value` turns `serde_json` objects into JS
/// `Map`s, which MapLibre and the interop's `data.type` checks cannot read.
pub fn json_value_to_js(value: &serde_json::Value) -> JsValue {
    JsValue::from_str(&value.to_string())
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "init")]
    pub fn init(lat: f64, lon: f64, zoom: u32);

    /// The heatmap page has the same map, without what the live map shows on it.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "initHeatmapPage")]
    pub fn init_heatmap_page(lat: f64, lon: f64, zoom: u32);

    /// Removes the heat too. Does nothing when the live map has taken the map back already.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "closeHeatmapPage")]
    pub fn close_heatmap_page();

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "disposeCopMap")]
    pub fn dispose_cop_map();

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setTheme")]
    pub fn set_theme(theme: &str);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setNodeMarker")]
    pub fn set_node_marker(node_id: &str, lat: f64, lon: f64, health_class: &str);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "removeNodeMarker")]
    pub fn remove_node_marker(node_id: &str);

    /// While on, the next tap opens the menu of that place and selects nothing.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setMapPointPicking")]
    pub fn set_map_point_picking(is_picking: bool);

    /// `evidence_text` is the word for "a node heard it and nothing more is known".
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setNodeHeardOnlyChip")]
    pub fn set_node_heard_only_chip(node_id: &str, lat: f64, lon: f64, evidence_text: &str, call_count: u32);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "removeNodeHeardOnlyChip")]
    pub fn remove_node_heard_only_chip(node_id: &str);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "pulseNodeHeardOnlyChip")]
    pub fn pulse_node_heard_only_chip(node_id: &str);

    /// JSON text `{areas, points, labels}`, see `layers::bird_entities`.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setBirdEntities")]
    pub fn set_bird_entities(drawing: &str);

    /// GeoJSON: a point for a located call, a polygon for one with a direction only.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setDetectionLayerData")]
    pub fn set_detection_layer_data(data: &JsValue);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setTrackMarker")]
    pub fn set_track_marker(
        track_id: &str,
        lat: f64,
        lon: f64,
        label: &str,
        tqi: f64,
        status: &str,
        last_update_ns: f64,
        track_kind: &str,
        // "" when unclassified.
        label_category: &str,
        provisional: bool,
    );

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setTrackVelocityVector")]
    pub fn set_track_velocity_vector(
        track_id: &str,
        lat: f64,
        lon: f64,
        vel_lat: f64,
        vel_lon: f64,
        status: &str,
        provisional: bool,
    );

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "removeTrack")]
    pub fn remove_track(track_id: &str);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "pulseTrackMarker")]
    pub fn pulse_track_marker(track_id: &str);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setZone")]
    pub fn set_zone(zone_id: &str, latlngs: &JsValue, label: &str);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "removeZone")]
    pub fn remove_zone(zone_id: &str);

    /// `on_event(kind, index, lat, lon)`: what is done to the points; see `OutlineEvent`.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "beginZoneDraft")]
    pub fn begin_zone_draft(on_event: &js_sys::Function);

    /// JSON text `{points, selected, clicks_add_points, is_locked}`.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "showZoneDraft")]
    pub fn show_zone_draft(state: &str);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "endZoneDraft")]
    pub fn end_zone_draft();

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "fitMapToZoneDraft")]
    pub fn fit_map_to_zone_draft();

    /// `[lat, lon]` of the middle of what no dock or panel covers; `None` before there is a map.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "freeMapCenter")]
    pub fn free_map_center() -> Option<Vec<f64>>;

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "panTo")]
    pub fn pan_to(lat: f64, lon: f64);

    /// Whether the live map was moved, by a person or to something, since the app was opened.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "liveMapHasItsPlace")]
    pub fn live_map_has_its_place() -> bool;

    /// Goes up with every movement of the live map by a person, so that two readings tell of one between them.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "liveMapMovesByPerson")]
    pub fn live_map_moves_by_person() -> u32;

    /// GeoJSON text to draw as the highlight; an empty collection removes it.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setCopHighlight")]
    pub fn set_cop_highlight(feature_collection: &str);

    /// Raises the item's marker above its neighbours; `set_cop_highlight` draws.
    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "highlightCopItem")]
    pub fn highlight_cop_item(kind: &str, id: &str);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "clearCopHighlight")]
    pub fn clear_cop_highlight();

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setCopUncertainty")]
    pub fn set_cop_uncertainty(kind: &str, id: &str, lat: f64, lon: f64, covariance: &JsValue);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "clearCopUncertainty")]
    pub fn clear_cop_uncertainty();

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setCopSelectionCallback")]
    pub fn set_cop_selection_callback(callback: &js_sys::Function);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setCopSelectionCallback")]
    pub fn set_cop_selection_callback_value(callback: &JsValue);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setContextMenuCallback")]
    pub fn set_context_menu_callback(callback: &js_sys::Function);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setContextMenuCallback")]
    pub fn set_context_menu_callback_value(callback: &JsValue);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setHeatmapPoints")]
    pub fn set_heatmap_points(points: &JsValue, max_intensity: f64);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "clearHeatmap")]
    pub fn clear_heatmap();

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "ensureLayer")]
    pub fn ensure_layer(layer_id: &str, spec: &JsValue);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setLayerData")]
    pub fn set_layer_data(layer_id: &str, data: &JsValue);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "removeLayer")]
    pub fn remove_layer(layer_id: &str);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setImageOverlay")]
    pub fn set_image_overlay(layer_id: &str, url: &str, corners: &JsValue, opacity: f64);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "setGeoJsonOverlay")]
    pub fn set_geojson_overlay(layer_id: &str, data: &JsValue, opacity: f64);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "removeMapOverlay")]
    pub fn remove_map_overlay(layer_id: &str);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "fitBoundsLatLons")]
    pub fn fit_bounds_latlons(points: &JsValue);

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "invalidateMapSize")]
    pub fn invalidate_map_size();

    #[wasm_bindgen(js_namespace = ["globalThis", "mapInterop"], js_name = "resize")]
    pub fn resize();
}
