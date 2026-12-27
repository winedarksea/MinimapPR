use serde::{Deserialize, Serialize};

/// Together they leave at least 700 px of map on a 1440 px screen.
const DEFAULT_LEFT_DOCK_WIDTH_PX: f64 = 300.0;
const DEFAULT_RIGHT_DOCK_WIDTH_PX: f64 = 380.0;
pub const MIN_DOCK_WIDTH_PX: f64 = 280.0;
pub const MAX_DOCK_WIDTH_PX: f64 = 520.0;
/// Room for the status ribbon and a strip of map between the docks, whatever their width.
pub const MIN_CENTER_WIDTH_PX: f64 = 280.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DockSide {
    Left,
    Right,
}

impl DockSide {
    pub fn name(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }

    pub fn opposite(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }

    fn default_width_px(self) -> f64 {
        match self {
            Self::Left => DEFAULT_LEFT_DOCK_WIDTH_PX,
            Self::Right => DEFAULT_RIGHT_DOCK_WIDTH_PX,
        }
    }

    pub fn clamp_width(self, width_px: f64) -> f64 {
        if width_px.is_finite() {
            width_px.clamp(MIN_DOCK_WIDTH_PX, MAX_DOCK_WIDTH_PX)
        } else {
            self.default_width_px()
        }
    }
}

/// A stored layout may lack fields added later; each then takes its default.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub struct WorkspaceLayout {
    /// The cards; the summary of the nodes' health always shows. Not the older
    /// `nodes_open`, stored as true for everybody, which would open the cards.
    pub node_cards_open: bool,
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

impl Default for WorkspaceLayout {
    fn default() -> Self {
        Self {
            node_cards_open: false,
            tracks_open: true,
            detections_open: true,
            alerts_open: true,
            zones_open: false,
            rf_open: false,
            seismic_open: false,
            speech_open: false,
            left_dock_width_px: DEFAULT_LEFT_DOCK_WIDTH_PX,
            right_dock_width_px: DEFAULT_RIGHT_DOCK_WIDTH_PX,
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
        assert!(!layout.detections_open && layout.tracks_open && layout.zones_open);
        assert!(!layout.speech_open);
    }

    #[test]
    fn a_layout_of_the_360_px_build_keeps_its_widths_and_starts_with_closed_node_cards() {
        let stored = r#"{"nodes_open":true,"tracks_open":false,"detections_open":true,"alerts_open":false,
            "zones_open":true,"rf_open":true,"seismic_open":true,"speech_open":true,
            "left_dock_width_px":360.0,"right_dock_width_px":519.0}"#;
        let layout: WorkspaceLayout = serde_json::from_str(stored).unwrap();
        let expected = WorkspaceLayout {
            node_cards_open: false,
            tracks_open: false,
            detections_open: true,
            alerts_open: false,
            zones_open: true,
            rf_open: true,
            seismic_open: true,
            speech_open: true,
            left_dock_width_px: 360.0,
            right_dock_width_px: 519.0,
        };
        assert_eq!(layout, expected);
        let stored_again: WorkspaceLayout =
            serde_json::from_str(&serde_json::to_string(&layout).unwrap()).unwrap();
        assert_eq!(stored_again, expected);
    }
}
