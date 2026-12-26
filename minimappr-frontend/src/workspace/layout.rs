use serde::{Deserialize, Serialize};

pub const DEFAULT_DOCK_WIDTH_PX: f64 = 360.0;
pub const MIN_DOCK_WIDTH_PX: f64 = 280.0;
pub const MAX_DOCK_WIDTH_PX: f64 = 520.0;

/// A stored layout may lack fields added later; each then takes its default.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub struct WorkspaceLayout {
    pub nodes_open: bool,
    pub tracks_open: bool,
    pub detections_open: bool,
    pub alerts_open: bool,
    pub zones_open: bool,
    pub rf_open: bool,
    pub seismic_open: bool,
    pub speech_open: bool,
    pub left_dock_width_px: f64,
    pub right_dock_width_px: f64,
}

pub fn clamp_dock_width(width_px: f64) -> f64 {
    if width_px.is_finite() {
        width_px.clamp(MIN_DOCK_WIDTH_PX, MAX_DOCK_WIDTH_PX)
    } else {
        DEFAULT_DOCK_WIDTH_PX
    }
}

impl Default for WorkspaceLayout {
    fn default() -> Self {
        Self {
            nodes_open: true,
            tracks_open: true,
            detections_open: true,
            alerts_open: true,
            zones_open: false,
            rf_open: false,
            seismic_open: false,
            speech_open: false,
            left_dock_width_px: DEFAULT_DOCK_WIDTH_PX,
            right_dock_width_px: DEFAULT_DOCK_WIDTH_PX,
        }
    }
}

impl WorkspaceLayout {
    pub fn load() -> Self {
        crate::prefs::get_json(crate::prefs::KEY_WORKSPACE).unwrap_or_default()
    }

    pub fn save(&self) {
        crate::prefs::set_json(crate::prefs::KEY_WORKSPACE, self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As a build before `speech_open` (or before any later field) stored it.
    #[test]
    fn a_layout_saved_without_newer_fields_keeps_its_widths_and_open_panes() {
        let stored = r#"{"nodes_open":false,"tracks_open":true,"detections_open":false,"alerts_open":true,
            "zones_open":true,"rf_open":false,"seismic_open":false,
            "left_dock_width_px":300.0,"right_dock_width_px":480.0}"#;
        let layout: WorkspaceLayout = serde_json::from_str(stored).unwrap();
        assert_eq!((layout.left_dock_width_px, layout.right_dock_width_px), (300.0, 480.0));
        assert!(!layout.nodes_open && !layout.detections_open && layout.zones_open);
        assert!(!layout.speech_open);
    }

    #[test]
    fn the_layout_of_the_previous_build_loads_unchanged() {
        let stored = r#"{"nodes_open":true,"tracks_open":false,"detections_open":true,"alerts_open":false,
            "zones_open":true,"rf_open":true,"seismic_open":true,"speech_open":true,
            "left_dock_width_px":281.0,"right_dock_width_px":519.0}"#;
        let layout: WorkspaceLayout = serde_json::from_str(stored).unwrap();
        let stored: serde_json::Value = serde_json::from_str(stored).unwrap();
        assert_eq!(serde_json::to_value(layout).unwrap(), stored);
    }
}
