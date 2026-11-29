//! URL construction for the object-recording export routes.
//!
//! Pure Rust (no `js_sys`) so `cargo test` can pin every URL natively; the
//! encoder matches `encodeURIComponent` for the characters session ids use.

/// One download button: the backend `/download/{format}` segment plus an
/// optional `?layout=` (trajectories only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectExportDownload {
    /// Manifest / route format key (`OBJECT_RECORDING_EXPORT_FORMATS`).
    pub export_format: &'static str,
    pub trajectory_layout: Option<&'static str>,
    pub button_label: &'static str,
    pub description: &'static str,
}

pub const EXPORT_FORMAT_ADM: &str = "adm";
pub const EXPORT_FORMAT_AMBIX: &str = "ambix";
pub const EXPORT_FORMAT_IAMF: &str = "iamf";
pub const EXPORT_FORMAT_STEMS: &str = "stems";
pub const EXPORT_FORMAT_TRAJECTORIES: &str = "trajectories";
pub const EXPORT_FORMAT_RAW: &str = "raw";

/// Button order in the panel. Raw is served from the raw store, not the manifest.
pub const OBJECT_EXPORT_DOWNLOADS: [ObjectExportDownload; 7] = [
    ObjectExportDownload {
        export_format: EXPORT_FORMAT_ADM,
        trajectory_layout: None,
        button_label: "ADM",
        description: "ADM BWF WAV: bed + one audio object per source with its trajectory",
    },
    ObjectExportDownload {
        export_format: EXPORT_FORMAT_AMBIX,
        trajectory_layout: None,
        button_label: "AmbiX 3OA",
        description: "Third-order AmbiX (ACN/SN3D, 16 ch) mixdown of bed + objects",
    },
    ObjectExportDownload {
        export_format: EXPORT_FORMAT_IAMF,
        trajectory_layout: None,
        button_label: "IAMF",
        description: "IAMF (third-order scene) encoded from the mixdown",
    },
    ObjectExportDownload {
        export_format: EXPORT_FORMAT_STEMS,
        trajectory_layout: None,
        button_label: "Stems",
        description: "Zip of per-object mono stems, the residual bed and the manifest",
    },
    ObjectExportDownload {
        export_format: EXPORT_FORMAT_TRAJECTORIES,
        trajectory_layout: Some("json"),
        button_label: "Trajectories JSON",
        description: "Per-object direction samples and activity intervals (JSON)",
    },
    ObjectExportDownload {
        export_format: EXPORT_FORMAT_TRAJECTORIES,
        trajectory_layout: Some("csv"),
        button_label: "Trajectories CSV",
        description: "Per-object direction samples (CSV)",
    },
    ObjectExportDownload {
        export_format: EXPORT_FORMAT_RAW,
        trajectory_layout: None,
        button_label: "Raw",
        description: "Zip of the raw per-node capture store (re-render input)",
    },
];

/// Same unreserved set as `encodeURIComponent`.
pub fn encode_uri_component_pure(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        let unreserved = byte.is_ascii_alphanumeric()
            || matches!(
                byte,
                b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')'
            );
        if unreserved {
            encoded.push(byte as char);
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

fn recording_base_url(session_id: &str) -> String {
    format!(
        "/api/v1/recordings/{}",
        encode_uri_component_pure(session_id)
    )
}

pub fn recording_manifest_url(session_id: &str) -> String {
    format!("{}/manifest", recording_base_url(session_id))
}

pub fn recording_render_status_url(session_id: &str) -> String {
    format!("{}/render-status", recording_base_url(session_id))
}

pub fn recording_rerender_url(session_id: &str) -> String {
    format!("{}/rerender", recording_base_url(session_id))
}

pub fn object_export_download_url(session_id: &str, download: &ObjectExportDownload) -> String {
    let path = format!(
        "{}/download/{}",
        recording_base_url(session_id),
        download.export_format
    );
    match download.trajectory_layout {
        Some(layout) => format!("{path}?layout={layout}"),
        None => path,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn download(label: &str) -> ObjectExportDownload {
        *OBJECT_EXPORT_DOWNLOADS
            .iter()
            .find(|download| download.button_label == label)
            .expect("download exists")
    }

    #[test]
    fn every_download_button_targets_the_format_route() {
        let urls: Vec<String> = OBJECT_EXPORT_DOWNLOADS
            .iter()
            .map(|download| object_export_download_url("cap-1", download))
            .collect();
        assert_eq!(
            urls,
            vec![
                "/api/v1/recordings/cap-1/download/adm",
                "/api/v1/recordings/cap-1/download/ambix",
                "/api/v1/recordings/cap-1/download/iamf",
                "/api/v1/recordings/cap-1/download/stems",
                "/api/v1/recordings/cap-1/download/trajectories?layout=json",
                "/api/v1/recordings/cap-1/download/trajectories?layout=csv",
                "/api/v1/recordings/cap-1/download/raw",
            ]
        );
        assert_eq!(
            object_export_download_url("cap-1", &download("Trajectories CSV")),
            "/api/v1/recordings/cap-1/download/trajectories?layout=csv"
        );
    }

    #[test]
    fn manifest_status_and_rerender_urls() {
        assert_eq!(
            recording_manifest_url("abc"),
            "/api/v1/recordings/abc/manifest"
        );
        assert_eq!(
            recording_render_status_url("abc"),
            "/api/v1/recordings/abc/render-status"
        );
        assert_eq!(
            recording_rerender_url("abc"),
            "/api/v1/recordings/abc/rerender"
        );
    }

    #[test]
    fn session_id_is_percent_encoded_like_encode_uri_component() {
        assert_eq!(encode_uri_component_pure("a b/c?d"), "a%20b%2Fc%3Fd");
        assert_eq!(encode_uri_component_pure("id-1_x.y~z"), "id-1_x.y~z");
        assert_eq!(
            recording_manifest_url("a/b"),
            "/api/v1/recordings/a%2Fb/manifest"
        );
    }
}
