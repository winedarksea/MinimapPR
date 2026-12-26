//! Map overlay types and calls.

use gloo_net::http::Request;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct MapOverlay {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub content_url: String,
    pub mime: String,
    #[serde(default)]
    pub bounds: Vec<Vec<f64>>,
    pub opacity: f64,
    pub storey: Option<String>,
    #[serde(default)]
    pub enabled: bool,
    pub created_ns: i64,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct MapOverlayUpdate {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Vec<Vec<f64>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub storey: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
}

pub async fn list_overlays() -> Result<Vec<MapOverlay>, String> {
    let resp = Request::get("/api/v1/overlays")
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if resp.ok() {
        resp.json::<Vec<MapOverlay>>()
            .await
            .map_err(|error| error.to_string())
    } else {
        Err(resp.text().await.unwrap_or_default())
    }
}

pub async fn upload_overlay(
    file: web_sys::File,
    name: &str,
    kind: &str,
    bounds_json: &str,
    opacity: f64,
    storey: &str,
) -> Result<MapOverlay, String> {
    let form = web_sys::FormData::new().map_err(|error| format!("{error:?}"))?;
    form.append_with_str("name", name)
        .map_err(|error| format!("{error:?}"))?;
    form.append_with_str("kind", kind)
        .map_err(|error| format!("{error:?}"))?;
    form.append_with_str("opacity", &opacity.to_string())
        .map_err(|error| format!("{error:?}"))?;
    if !bounds_json.trim().is_empty() {
        form.append_with_str("bounds", bounds_json)
            .map_err(|error| format!("{error:?}"))?;
    }
    if !storey.trim().is_empty() {
        form.append_with_str("storey", storey.trim())
            .map_err(|error| format!("{error:?}"))?;
    }
    let filename = file.name();
    form.append_with_blob_and_filename("file", &file, &filename)
        .map_err(|error| format!("{error:?}"))?;

    let resp = Request::post("/api/v1/overlays")
        .body(form)
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if resp.ok() {
        resp.json::<MapOverlay>()
            .await
            .map_err(|error| error.to_string())
    } else {
        Err(resp.text().await.unwrap_or_default())
    }
}

pub async fn patch_overlay(
    overlay_id: &str,
    update: MapOverlayUpdate,
) -> Result<MapOverlay, String> {
    let encoded = js_sys::encode_uri_component(overlay_id)
        .as_string()
        .unwrap_or_default();
    let url = format!("/api/v1/overlays/{encoded}");
    let resp = Request::patch(&url)
        .header("Content-Type", "application/json")
        .body(serde_json::to_string(&update).unwrap_or_default())
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if resp.ok() {
        resp.json::<MapOverlay>()
            .await
            .map_err(|error| error.to_string())
    } else {
        Err(resp.text().await.unwrap_or_default())
    }
}

pub async fn delete_overlay(overlay_id: &str) -> Result<(), String> {
    let encoded = js_sys::encode_uri_component(overlay_id)
        .as_string()
        .unwrap_or_default();
    let url = format!("/api/v1/overlays/{encoded}");
    let resp = Request::delete(&url)
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if resp.ok() {
        Ok(())
    } else {
        Err(resp.text().await.unwrap_or_default())
    }
}
