//! Saving server settings.

use crate::state::ConfigSnapshot;
use gloo_net::http::Request;

pub enum ConfigSaveProblem {
    /// Nothing was stored. The raw reason, for `readable_refusal`.
    Refused(String),
    /// Stored, but the page does not know the new configuration.
    SavedWithUnreadableAnswer,
}

pub async fn patch_config(updates: serde_json::Value) -> Result<ConfigSnapshot, ConfigSaveProblem> {
    let refused = |error: gloo_net::Error| ConfigSaveProblem::Refused(error.to_string());
    let answer = Request::patch("/api/v1/config")
        .header("Content-Type", "application/json")
        .body(updates.to_string())
        .map_err(refused)?
        .send()
        .await
        .map_err(refused)?;
    if !answer.ok() {
        return Err(ConfigSaveProblem::Refused(answer.text().await.unwrap_or_default()));
    }
    answer.json().await.map_err(|_| ConfigSaveProblem::SavedWithUnreadableAnswer)
}
