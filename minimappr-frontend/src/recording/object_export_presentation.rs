//! Pure view-model logic for the object export panel: which download buttons
//! are enabled (and why not), per-object diagnostics text, stop reasons.
//! Kept free of Leptos/js so it is unit-tested natively.

use super::object_export_types::{
    ManifestObjectEntry, RecordingRenderStatus, SessionManifest, RENDER_STATUS_COMPLETED,
    RENDER_STATUS_PENDING, RENDER_STATUS_RENDERING,
};
use super::object_export_urls::{ObjectExportDownload, EXPORT_FORMAT_RAW};

const NANOSECONDS_PER_SECOND: f64 = 1e9;

/// A download button's state: `Ok(())` = enabled, `Err(reason)` = disabled with tooltip.
pub type DownloadAvailability = Result<(), String>;

/// Decide one button's state from the live render status (fresher during a
/// re-render) and the manifest entry (the index the download route reads).
pub fn download_availability(
    download: &ObjectExportDownload,
    render_status: Option<&RecordingRenderStatus>,
    manifest: Option<&SessionManifest>,
    manifest_error: Option<&str>,
) -> DownloadAvailability {
    if download.export_format == EXPORT_FORMAT_RAW {
        return match render_status {
            Some(status) if status.raw_store_available => Ok(()),
            Some(_) => {
                Err("Raw store not available (never written or removed by retention)".into())
            }
            None => Err("Render status not loaded".into()),
        };
    }
    if let Some(live_status) =
        render_status.and_then(|status| status.render_status.get(download.export_format))
    {
        if live_status == RENDER_STATUS_PENDING || live_status == RENDER_STATUS_RENDERING {
            return Err(format!("{} is {live_status}…", download.export_format));
        }
    }
    let Some(manifest) = manifest else {
        return Err(match manifest_error {
            Some(error) => format!("No manifest: {error}"),
            None => "Manifest not loaded".into(),
        });
    };
    let Some(entry) = manifest.artifacts.get(download.export_format) else {
        return Err(format!(
            "{} was not rendered for this session",
            download.export_format
        ));
    };
    if entry.status == RENDER_STATUS_COMPLETED {
        return Ok(());
    }
    Err(match &entry.error {
        Some(error) if !error.is_empty() => {
            format!("{} {}: {error}", download.export_format, entry.status)
        }
        _ => format!("{} is {}", download.export_format, entry.status),
    })
}

/// Total active (gated-on) time of one object, seconds.
pub fn object_active_seconds(entry: &ManifestObjectEntry) -> f64 {
    entry
        .activity_intervals
        .iter()
        .map(|interval| (interval.end_ns - interval.start_ns).max(0) as f64)
        .sum::<f64>()
        / NANOSECONDS_PER_SECOND
}

/// Label shown in the object column: species/class label, else the source id.
pub fn object_display_label(entry: &ManifestObjectEntry) -> String {
    entry
        .label
        .clone()
        .filter(|label| !label.is_empty())
        .unwrap_or_else(|| entry.source_id.clone())
}

/// Severity of the extractor diagnostics for one object (drives badge colour).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectDiagnosticsSeverity {
    Nominal,
    Degraded,
}

/// Short badge text + full tooltip for the covariance tier and dropped nulls.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectDiagnosticsBadge {
    pub badge_text: String,
    pub tooltip: String,
    pub severity: ObjectDiagnosticsSeverity,
}

pub fn object_diagnostics_badge(entry: &ManifestObjectEntry) -> ObjectDiagnosticsBadge {
    let (tier_text, tier_explanation, tier_degraded) = match entry.covariance_tier.as_deref() {
        Some("target_silent_frames") => (
            "noise cov",
            "Noise covariance from target-silent frames",
            false,
        ),
        Some("target_silent_frames_leak_robust") => (
            "noise cov (robust)",
            "Noise covariance from target-silent frames, leak-robust loading",
            false,
        ),
        Some("spatially_white") => (
            "white",
            "Too few target-silent frames: spatially white noise model",
            true,
        ),
        Some(_) => ("unknown tier", "Unrecognised covariance tier", true),
        None => ("no stem", "No stem was extracted for this source", true),
    };
    let mut badge_text = tier_text.to_string();
    let mut tooltip_lines = vec![format!(
        "{tier_explanation} ({})",
        entry.covariance_tier.as_deref().unwrap_or("none")
    )];
    if !entry.nulled_source_ids.is_empty() {
        tooltip_lines.push(format!("Nulled: {}", entry.nulled_source_ids.join(", ")));
    }
    if !entry.dropped_nulls.is_empty() {
        badge_text.push_str(&format!(" · {} dropped", entry.dropped_nulls.len()));
        for dropped in &entry.dropped_nulls {
            tooltip_lines.push(format!(
                "Dropped null {}: {} ({:.1}° apart, {} frames)",
                dropped.interferer_source_id,
                dropped.reason,
                dropped.angular_separation_deg,
                dropped.affected_frame_count
            ));
        }
    }
    for note in &entry.gain_notes {
        tooltip_lines.push(note.clone());
    }
    let severity = if tier_degraded || !entry.dropped_nulls.is_empty() {
        ObjectDiagnosticsSeverity::Degraded
    } else {
        ObjectDiagnosticsSeverity::Nominal
    };
    ObjectDiagnosticsBadge {
        badge_text,
        tooltip: tooltip_lines.join("\n"),
        severity,
    }
}

/// Operator-facing text for `CaptureStopReason`; None for an operator stop
/// (the normal case is not worth a badge).
pub fn stop_reason_notice(
    stop_reason: Option<&str>,
    session_duration_seconds: Option<f64>,
) -> Option<String> {
    match stop_reason? {
        "operator" => None,
        "max_duration" => Some(match session_duration_seconds {
            Some(cap) => format!("Auto-stopped at the {} cap", format_duration_compact(cap)),
            None => "Auto-stopped at the max-duration cap".into(),
        }),
        "error" => Some("Stopped by an error".into()),
        "stale" => Some("Stopped: found stale (no live capture)".into()),
        other => Some(format!("Stopped: {other}")),
    }
}

/// `90` -> `1m 30s`, `300` -> `5m`, `3600` -> `1h`.
pub fn format_duration_compact(seconds: f64) -> String {
    let total = seconds.max(0.0).round() as u64;
    let (hours, minutes, secs) = (total / 3600, (total % 3600) / 60, total % 60);
    let mut parts = Vec::new();
    if hours > 0 {
        parts.push(format!("{hours}h"));
    }
    if minutes > 0 {
        parts.push(format!("{minutes}m"));
    }
    if secs > 0 || parts.is_empty() {
        parts.push(format!("{secs}s"));
    }
    parts.join(" ")
}

#[cfg(test)]
#[path = "object_export_presentation_tests.rs"]
mod tests;
