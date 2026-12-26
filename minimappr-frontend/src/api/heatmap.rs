//! Located calls per bin, for the heatmap page and the live map's heat layer.

use gloo_net::http::Request;
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct HeatmapBin {
    pub lat: f64,
    pub lon: f64,
    pub weight: u32,
}

/// Calls the map cannot show, by reason.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub struct ExcludedCalls {
    /// Their distance is an assumption.
    pub direction_only: u32,
    /// Their stored position is the node's.
    pub heard_only: u32,
    /// Located, but stored without latitude and longitude.
    pub no_map_position: u32,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct HeatmapResponse {
    /// The heaviest bins, at most as many as asked for.
    pub bins: Vec<HeatmapBin>,
    pub bin_count: u32,
    /// Over all bins, also those not sent.
    pub located_calls: u32,
    pub excluded: ExcludedCalls,
}

pub async fn fetch_heatmap(window: &str) -> Result<HeatmapResponse, String> {
    let encoded_window = js_sys::encode_uri_component(window)
        .as_string()
        .unwrap_or_else(|| "1h".to_string());
    let url = format!("/api/v1/analytics/heatmap?window={encoded_window}&bin=0.0001&max_bins=5000");
    let resp = Request::get(&url)
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if resp.ok() {
        resp.json::<HeatmapResponse>()
            .await
            .map_err(|error| error.to_string())
    } else {
        Err(resp.text().await.unwrap_or_default())
    }
}
