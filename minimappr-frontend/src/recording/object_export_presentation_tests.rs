use super::*;
use crate::recording::object_export_types::{
    ManifestActivityInterval, ManifestArtifactEntry, ManifestBedInfo, ManifestDroppedNull,
};
use crate::recording::object_export_urls::OBJECT_EXPORT_DOWNLOADS;
use std::collections::BTreeMap;

fn download(export_format: &str) -> ObjectExportDownload {
    *OBJECT_EXPORT_DOWNLOADS
        .iter()
        .find(|download| download.export_format == export_format)
        .expect("download exists")
}

fn object_entry() -> ManifestObjectEntry {
    ManifestObjectEntry {
        source_id: "src-0".into(),
        track_id: Some("trk-1".into()),
        node_id: "n1".into(),
        trajectory_origin: "live_track".into(),
        stem_file: None,
        trajectory_file: None,
        activity_intervals: vec![
            ManifestActivityInterval {
                start_ns: 0,
                end_ns: 1_500_000_000,
            },
            ManifestActivityInterval {
                start_ns: 2_000_000_000,
                end_ns: 2_500_000_000,
            },
        ],
        covariance_tier: Some("target_silent_frames".into()),
        nulled_source_ids: vec![],
        dropped_nulls: vec![],
        distance_observed: true,
        label: None,
        label_category: None,
        gain_notes: vec![],
    }
}

fn manifest_with(artifacts: &[(&str, &str, Option<&str>)]) -> SessionManifest {
    SessionManifest {
        session_id: "s".into(),
        start_time_ns: 0,
        end_time_ns: 1,
        node_ids: vec![],
        render_backend: "python".into(),
        is_rerender: false,
        objects: vec![],
        bed: ManifestBedInfo {
            ambisonic_order: 1,
            channel_count: 4,
            mixdown_ambisonic_order: 3,
            residual_bed_mic_domain: true,
            bed_file: None,
        },
        artifacts: artifacts
            .iter()
            .map(|(name, status, error)| {
                (
                    name.to_string(),
                    ManifestArtifactEntry {
                        export_format: name.to_string(),
                        status: status.to_string(),
                        size_bytes: None,
                        error: error.map(str::to_string),
                    },
                )
            })
            .collect::<BTreeMap<_, _>>(),
        notes: vec![],
    }
}

#[test]
fn completed_artifact_enables_the_button() {
    let manifest = manifest_with(&[("adm", "completed", None)]);
    assert_eq!(
        download_availability(&download("adm"), None, Some(&manifest), None),
        Ok(())
    );
}

#[test]
fn failed_artifact_disables_with_the_error_as_reason() {
    let manifest = manifest_with(&[("iamf", "failed", Some("ffmpeg exited 1"))]);
    assert_eq!(
        download_availability(&download("iamf"), None, Some(&manifest), None),
        Err("iamf failed: ffmpeg exited 1".into())
    );
}

#[test]
fn missing_manifest_entry_and_missing_manifest_have_reasons() {
    let manifest = manifest_with(&[]);
    assert!(
        download_availability(&download("stems"), None, Some(&manifest), None)
            .unwrap_err()
            .contains("not rendered")
    );
    assert_eq!(
        download_availability(
            &download("stems"),
            None,
            None,
            Some("session has no manifest")
        ),
        Err("No manifest: session has no manifest".into())
    );
}

#[test]
fn live_rendering_status_overrides_a_stale_completed_manifest() {
    let manifest = manifest_with(&[("ambix", "completed", None)]);
    let mut status = RecordingRenderStatus::default();
    status
        .render_status
        .insert("ambix".into(), "rendering".into());
    assert!(
        download_availability(&download("ambix"), Some(&status), Some(&manifest), None).is_err()
    );
}

#[test]
fn raw_download_follows_raw_store_availability_not_the_manifest() {
    let mut status = RecordingRenderStatus::default();
    assert!(download_availability(&download("raw"), Some(&status), None, None).is_err());
    status.raw_store_available = true;
    assert_eq!(
        download_availability(&download("raw"), Some(&status), None, None),
        Ok(())
    );
}

#[test]
fn active_seconds_sums_activity_intervals() {
    assert!((object_active_seconds(&object_entry()) - 2.0).abs() < 1e-9);
}

#[test]
fn display_label_prefers_label_over_source_id() {
    let mut entry = object_entry();
    assert_eq!(object_display_label(&entry), "src-0");
    entry.label = Some("Robin".into());
    assert_eq!(object_display_label(&entry), "Robin");
}

#[test]
fn diagnostics_badge_flags_white_tier_and_dropped_nulls() {
    let nominal = object_diagnostics_badge(&object_entry());
    assert_eq!(nominal.severity, ObjectDiagnosticsSeverity::Nominal);
    assert_eq!(nominal.badge_text, "noise cov");

    let mut entry = object_entry();
    entry.covariance_tier = Some("spatially_white".into());
    entry.dropped_nulls = vec![ManifestDroppedNull {
        interferer_source_id: "src-3".into(),
        reason: "too_close_to_target".into(),
        angular_separation_deg: 4.0,
        affected_frame_count: 9,
    }];
    let degraded = object_diagnostics_badge(&entry);
    assert_eq!(degraded.severity, ObjectDiagnosticsSeverity::Degraded);
    assert_eq!(degraded.badge_text, "white · 1 dropped");
    assert!(degraded
        .tooltip
        .contains("src-3: too_close_to_target (4.0° apart, 9 frames)"));
}

#[test]
fn stop_reason_notice_explains_auto_stop_and_hides_operator_stop() {
    assert_eq!(stop_reason_notice(Some("operator"), Some(300.0)), None);
    assert_eq!(stop_reason_notice(None, Some(300.0)), None);
    assert_eq!(
        stop_reason_notice(Some("max_duration"), Some(300.0)),
        Some("Auto-stopped at the 5m cap".into())
    );
    assert_eq!(
        stop_reason_notice(Some("error"), None),
        Some("Stopped by an error".into())
    );
}

#[test]
fn compact_duration_formatting() {
    assert_eq!(format_duration_compact(90.0), "1m 30s");
    assert_eq!(format_duration_compact(3600.0), "1h");
    assert_eq!(format_duration_compact(0.0), "0s");
}
