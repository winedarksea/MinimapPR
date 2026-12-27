//! Status and actions of the outbound Home Assistant MQTT bridge.

use gloo_net::http::Request;

/// Live state of the outbound Home Assistant MQTT bridge. A bridge that
/// was never built reports `connection_state: "disabled"`; 503/504 means the
/// ingest process that owns the bridge is down or stalled, so its state is unknown.
pub async fn get_hass_status() -> Result<crate::state::HassBridgeStatus, String> {
    let resp = Request::get("/api/v1/integrations/hass/status")
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if !resp.ok() {
        let http_status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(readable_error_detail(http_status, &body));
    }
    resp.json::<crate::state::HassBridgeStatus>()
        .await
        .map_err(|error| error.to_string())
}

/// Force a full discovery reconcile + snapshot on the bridge's next cycle.
pub async fn hass_republish_discovery() -> Result<(), String> {
    hass_action("/api/v1/integrations/hass/republish-discovery").await
}

/// Blank every retained topic the bridge published and clear its ledger.
pub async fn hass_purge_discovery() -> Result<(), String> {
    hass_action("/api/v1/integrations/hass/purge-discovery").await
}

/// Both actions return 503 when the bridge is absent or disabled, so surface the
/// body rather than treating non-2xx as an opaque failure.
async fn hass_action(url: &str) -> Result<(), String> {
    let resp = Request::post(url)
        .header("Content-Type", "application/json")
        .body("{}")
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if resp.ok() {
        return Ok(());
    }
    let http_status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    Err(readable_error_detail(http_status, &body))
}

/// The `detail` text of an API error, or the HTTP status when the body is not
/// ours to show (empty, or a proxy's HTML page).
fn readable_error_detail(http_status: u16, body: &str) -> String {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|value| value.get("detail").and_then(|d| d.as_str()).map(String::from))
        .unwrap_or_else(|| format!("the server answered HTTP {http_status}"))
}

#[cfg(test)]
mod tests {
    use super::readable_error_detail;

    #[test]
    fn hass_error_detail_shows_our_message_and_never_a_raw_body() {
        assert_eq!(
            readable_error_detail(504, r#"{"detail":"Ingest worker did not answer within 4 s"}"#),
            "Ingest worker did not answer within 4 s"
        );
        for body in ["", "<html>Bad gateway</html>", r#"{"detail":[1]}"#] {
            assert_eq!(readable_error_detail(502, body), "the server answered HTTP 502");
        }
    }
}
