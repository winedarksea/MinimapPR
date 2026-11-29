//! Fetches for the object-recording export routes (manifest, render status,
//! re-render). Downloads are plain `<a href download>` links built by
//! `object_export_urls`, so the browser streams them to disk.
//!
//! Unlike `api::expect_json`, a 404 here is meaningful (e.g. "session has no
//! manifest (not rendered yet)"), so the backend `detail` is always surfaced.

use super::api::extract_error_detail;
use super::object_export_types::{
    RecordingRenderStatus, RecordingRerenderAccepted, SessionManifest,
};
use super::object_export_urls::{
    recording_manifest_url, recording_render_status_url, recording_rerender_url,
};
use gloo_net::http::{Request, Response};

async fn json_or_detail<T: serde::de::DeserializeOwned>(response: Response) -> Result<T, String> {
    if response.ok() {
        return response
            .json::<T>()
            .await
            .map_err(|error| error.to_string());
    }
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    Err(extract_error_detail(&body).unwrap_or_else(|| {
        if body.is_empty() {
            format!("HTTP {status}")
        } else {
            body
        }
    }))
}

pub async fn fetch_session_manifest(session_id: &str) -> Result<SessionManifest, String> {
    let response = Request::get(&recording_manifest_url(session_id))
        .send()
        .await
        .map_err(|error| error.to_string())?;
    json_or_detail(response).await
}

pub async fn fetch_render_status(session_id: &str) -> Result<RecordingRenderStatus, String> {
    let response = Request::get(&recording_render_status_url(session_id))
        .send()
        .await
        .map_err(|error| error.to_string())?;
    json_or_detail(response).await
}

/// Queue a re-render of every enabled format from the stored raw audio.
pub async fn request_rerender(session_id: &str) -> Result<RecordingRerenderAccepted, String> {
    // `{}` = formats: None -> every enabled format except raw (server default).
    let response = Request::post(&recording_rerender_url(session_id))
        .header("Content-Type", "application/json")
        .body("{}")
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    json_or_detail(response).await
}
