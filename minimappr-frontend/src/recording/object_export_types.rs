//! Wire types for the object-recording export routes (R12):
//! `GET /api/v1/recordings/{id}/manifest`, `.../render-status`, `POST .../rerender`.
//!
//! Only the fields the UI renders are declared; serde ignores the rest, so the
//! manifest can grow without breaking the page. Nanosecond times stay `i64`
//! (serde_json parses the text itself, so they are exact in wasm too).

use serde::Deserialize;
use std::collections::BTreeMap;

/// `RenderStatus` values (`minimappr/object_render/types.py`).
pub const RENDER_STATUS_PENDING: &str = "pending";
pub const RENDER_STATUS_RENDERING: &str = "rendering";
pub const RENDER_STATUS_COMPLETED: &str = "completed";

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ManifestActivityInterval {
    pub start_ns: i64,
    pub end_ns: i64,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ManifestDroppedNull {
    pub interferer_source_id: String,
    /// `DroppedNullReason` value.
    pub reason: String,
    pub angular_separation_deg: f64,
    pub affected_frame_count: i64,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ManifestObjectEntry {
    pub source_id: String,
    pub track_id: Option<String>,
    pub node_id: String,
    /// `TrajectoryOrigin` value.
    pub trajectory_origin: String,
    #[serde(default)]
    pub stem_file: Option<String>,
    #[serde(default)]
    pub trajectory_file: Option<String>,
    #[serde(default)]
    pub activity_intervals: Vec<ManifestActivityInterval>,
    /// `CovarianceTier` value; None when no stem was extracted.
    #[serde(default)]
    pub covariance_tier: Option<String>,
    #[serde(default)]
    pub nulled_source_ids: Vec<String>,
    #[serde(default)]
    pub dropped_nulls: Vec<ManifestDroppedNull>,
    /// False when any direction sample used the nominal (unobserved) distance.
    pub distance_observed: bool,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub label_category: Option<String>,
    #[serde(default)]
    pub gain_notes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ManifestBedInfo {
    pub ambisonic_order: u32,
    pub channel_count: u32,
    pub mixdown_ambisonic_order: u32,
    pub residual_bed_mic_domain: bool,
    #[serde(default)]
    pub bed_file: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ManifestArtifactEntry {
    pub export_format: String,
    /// `RenderStatus` value.
    pub status: String,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SessionManifest {
    pub session_id: String,
    pub start_time_ns: i64,
    pub end_time_ns: i64,
    #[serde(default)]
    pub node_ids: Vec<String>,
    pub render_backend: String,
    pub is_rerender: bool,
    #[serde(default)]
    pub objects: Vec<ManifestObjectEntry>,
    pub bed: ManifestBedInfo,
    #[serde(default)]
    pub artifacts: BTreeMap<String, ManifestArtifactEntry>,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// `GET /api/v1/recordings/{id}/render-status`.
#[derive(Clone, Debug, PartialEq, Default, Deserialize)]
pub struct RecordingRenderStatus {
    pub session_id: String,
    /// export format -> `RenderStatus` value (live; fresher than the manifest during a re-render).
    #[serde(default)]
    pub render_status: BTreeMap<String, String>,
    /// export format (or `"pipeline"`) -> error text.
    #[serde(default)]
    pub render_errors: BTreeMap<String, String>,
    #[serde(default)]
    pub object_count: Option<u32>,
    #[serde(default)]
    pub render_backend: Option<String>,
    #[serde(default)]
    pub manifest_available: bool,
    #[serde(default)]
    pub raw_store_available: bool,
    #[serde(default)]
    pub rerender_in_progress: bool,
}

impl RecordingRenderStatus {
    /// True while a re-render job runs or any format is still pending/rendering.
    pub fn render_in_flight(&self) -> bool {
        self.rerender_in_progress
            || self
                .render_status
                .values()
                .any(|status| status == RENDER_STATUS_PENDING || status == RENDER_STATUS_RENDERING)
    }
}

/// `POST /api/v1/recordings/{id}/rerender` (202).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct RecordingRerenderAccepted {
    pub session_id: String,
    pub state: String,
    #[serde(default)]
    pub export_formats: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_parses_the_backend_json_shape_and_ignores_unknown_fields() {
        let json = r#"{
            "kind": "minimappr_object_recording_session", "schema_version": 1,
            "session_id": "s1", "created_ns": 1, "start_time_ns": 1700000000000000000,
            "end_time_ns": 1700000060000000000, "node_ids": ["n1"],
            "listener_pose": {"listener_id": "n1", "position_site_m": [0,0,0]},
            "render_backend": "python", "is_rerender": false, "config_snapshot": {},
            "objects": [{
                "source_id": "src-0", "track_id": "trk-7", "node_id": "n1",
                "trajectory_origin": "offline_onset_localizer", "stem_file": "stems/src-0.wav",
                "trajectory_file": null,
                "activity_intervals": [{"start_ns": 1700000000000000000, "end_ns": 1700000002500000000}],
                "covariance_tier": "spatially_white", "nulled_source_ids": [],
                "dropped_nulls": [{"interferer_source_id": "src-1", "reason": "null_budget_exceeded",
                                   "angular_separation_deg": 12.5, "affected_frame_count": 40}],
                "provenance_counts": {"offline_onset_localizer": 12},
                "distance_observed": false, "label": "American Robin", "label_category": "bird",
                "gain_notes": []
            }],
            "bed": {"ambisonic_order": 1, "channel_count": 4, "mixdown_ambisonic_order": 3,
                    "residual_bed_mic_domain": true, "bed_file": "bed.wav",
                    "channel_ordering": "ACN", "normalization": "SN3D", "listener_frame": "x"},
            "artifacts": {"adm": {"export_format": "adm", "status": "failed", "path": null,
                                  "size_bytes": null, "sha256": null, "error": "ear missing"}},
            "raw_store": null, "notes": []
        }"#;
        let manifest: SessionManifest = serde_json::from_str(json).expect("manifest parses");
        assert_eq!(manifest.objects.len(), 1);
        assert_eq!(
            manifest.objects[0].dropped_nulls[0].affected_frame_count,
            40
        );
        assert_eq!(
            manifest.objects[0].activity_intervals[0].end_ns,
            1_700_000_002_500_000_000
        );
        assert_eq!(
            manifest.artifacts["adm"].error.as_deref(),
            Some("ear missing")
        );
        assert_eq!(manifest.bed.mixdown_ambisonic_order, 3);
    }

    #[test]
    fn render_in_flight_tracks_job_flag_and_pending_formats() {
        let mut status = RecordingRenderStatus::default();
        assert!(!status.render_in_flight());
        status
            .render_status
            .insert("adm".into(), RENDER_STATUS_COMPLETED.into());
        assert!(!status.render_in_flight());
        status
            .render_status
            .insert("iamf".into(), RENDER_STATUS_RENDERING.into());
        assert!(status.render_in_flight());
        status.render_status.clear();
        status.rerender_in_progress = true;
        assert!(status.render_in_flight());
    }
}
