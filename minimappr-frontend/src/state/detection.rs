//! `Detection`: one heard call as the server reports it.

use super::models::{ContributorSummary, GeoPoint};
use serde::{Deserialize, Deserializer, Serialize};

/// Solve-time bearing (`feature_summary.localization_solve_bearing`, backend
/// `DetectionSolveBearing`): the ray from the contributing-sensor centroid, so
/// every reporter of one solve draws the same wedge. Compass degrees.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DetectionSolveBearing {
    pub origin_node_id: String,
    pub origin_geo: Option<GeoPoint>,
    pub bearing_deg: f64,
    pub half_width_deg: f64,
    pub elevation_deg: f64,
    pub range_min_m: Option<f64>,
    pub range_max_m: Option<f64>,
    pub range_projection_mode: Option<String>,
    pub range_observable: bool,
}

/// A person's decision on a detection (`DetectionReviewState` on the server).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewState {
    Unreviewed,
    Confirmed,
    Rejected,
    /// Not sent, or a value this build does not know. Never treat as unreviewed.
    #[default]
    Unknown,
}

impl ReviewState {
    pub fn from_wire(value: Option<&str>) -> Self {
        match value {
            Some("unreviewed") => Self::Unreviewed,
            Some("confirmed") => Self::Confirmed,
            Some("rejected") => Self::Rejected,
            _ => Self::Unknown,
        }
    }

    #[allow(dead_code)] // First used by 1D.
    pub fn as_text(self) -> &'static str {
        match self {
            Self::Unreviewed => "Unreviewed",
            Self::Confirmed => "Confirmed",
            Self::Rejected => "Rejected",
            Self::Unknown => "Review status unknown",
        }
    }
}

impl<'de> Deserialize<'de> for ReviewState {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = serde_json::Value::deserialize(deserializer)?;
        Ok(Self::from_wire(raw.as_str()))
    }
}

/// Decoded by `detection_wire` (accepts flat REST and nested live shapes).
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Detection {
    /// Equal to the server's `id`: use it for links, requests, birds and alerts.
    pub event_id: String,
    pub node_id: Option<String>,
    pub reporting_modality: Option<String>,
    pub spatial_display_mode: Option<String>,
    pub localization_range_projection_mode: Option<String>,
    pub localization_range_observability: Option<f64>,
    pub localization_method: Option<String>,
    pub capability_tier: Option<String>,
    pub solve_bearing: Option<DetectionSolveBearing>,
    /// The call itself gave only a direction; its position is its track's.
    pub position_is_carried_over_from_track: bool,
    /// The model's label. A person's is `review_label`.
    pub label: Option<String>,
    pub label_category: Option<String>,
    /// Confidence of the *location*, not of the species.
    pub confidence: Option<f64>,
    /// The model's ID score for `label`.
    pub label_confidence: Option<f64>,
    /// When the sound arrived (wire `timestamp_ns`).
    pub sound_time_ns: Option<i64>,
    /// When the server reported it (wire `tor_ns`); later than the sound.
    pub report_time_ns: Option<i64>,
    pub position_m: Option<Vec<f64>>,
    pub position_geo: Option<GeoPoint>,
    pub position_covariance_m2: Option<Vec<Vec<f64>>>,
    pub has_audio: Option<bool>,
    pub snippet_path: Option<String>,
    pub track_id: Option<String>,
    pub contributors: Vec<ContributorSummary>,
    pub review_state: ReviewState,
    pub review_label: Option<String>,
    pub review_label_category: Option<String>,
}

impl Detection {
    pub fn spatial_display_mode(&self) -> &str {
        self.spatial_display_mode
            .as_deref()
            .unwrap_or(match self.reporting_modality.as_deref() {
                Some("omni") => "node_only",
                _ => "localized",
            })
    }

    pub fn uncertainty_summary(&self) -> &'static str {
        match self.spatial_display_mode() {
            "node_only" => "Node heard this; no bearing/range localization.",
            "bearing_only" => "Bearing/elevation estimate; range weak.",
            _ => "Localized estimate; ellipse shows selected covariance.",
        }
    }

    #[allow(dead_code)] // First used by 1B and 1D.
    /// The label a person confirmed in place of the model's. An unconfirmed
    /// proposal and a label equal to the model's are not corrections.
    pub fn corrected_label(&self) -> Option<&str> {
        self.review_label
            .as_deref()
            .filter(|label| self.review_state == ReviewState::Confirmed && self.label.as_deref() != Some(*label))
    }
}
