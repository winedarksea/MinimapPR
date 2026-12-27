//! Alert rule types and the calls that load and save them.

use gloo_net::http::Request;
use serde::{Deserialize, Serialize};

fn default_rule_action_type() -> String {
    "alert".to_string()
}

fn default_rule_destination() -> String {
    "cop".to_string()
}

fn default_rule_priority() -> String {
    "normal".to_string()
}

fn default_rule_payload() -> serde_json::Value {
    serde_json::json!({})
}

fn default_rule_enabled() -> bool {
    true
}

fn default_rule_scope() -> String {
    "detection".to_string()
}

fn default_rule_actions() -> Vec<RuleAction> {
    vec![RuleAction::default()]
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct RuleAction {
    #[serde(rename = "type")]
    #[serde(default = "default_rule_action_type")]
    pub action_type: String,
    #[serde(default = "default_rule_destination")]
    pub destination: String,
    #[serde(default = "default_rule_priority")]
    pub priority: String,
    #[serde(default = "default_rule_payload")]
    pub payload: serde_json::Value,
}

impl Default for RuleAction {
    fn default() -> Self {
        Self {
            action_type: "alert".to_string(),
            destination: "cop".to_string(),
            priority: "normal".to_string(),
            payload: serde_json::json!({}),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct RuleCondition {
    #[serde(default)]
    pub label_categories: Vec<String>,
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub reporting_modalities: Vec<String>,
    #[serde(default)]
    pub zone_ids: Vec<String>,
    #[serde(default)]
    pub track_statuses: Vec<String>,
    #[serde(default)]
    pub source_types: Vec<String>,
    #[serde(default)]
    pub transcript_contains: Vec<String>,
    #[serde(default)]
    pub min_confidence: Option<f64>,
    /// Replaces `min_confidence` for calls that carry a candidate score.
    #[serde(default)]
    pub min_candidate_score: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct RuleModel {
    #[serde(default)]
    pub id: String,
    #[serde(default = "default_rule_enabled")]
    pub enabled: bool,
    #[serde(default = "default_rule_scope")]
    pub scope: String,
    #[serde(default)]
    pub when: RuleCondition,
    #[serde(default = "default_rule_actions")]
    pub actions: Vec<RuleAction>,
    #[serde(default)]
    pub cooldown_seconds: f64,
}

impl Default for RuleModel {
    fn default() -> Self {
        Self {
            id: String::new(),
            enabled: true,
            scope: "detection".to_string(),
            when: RuleCondition::default(),
            actions: vec![RuleAction::default()],
            cooldown_seconds: 0.0,
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct RulesConfigResponse {
    pub rules: Vec<RuleModel>,
    pub path: String,
    pub source: String,
}

pub async fn get_rules() -> Result<RulesConfigResponse, String> {
    let resp = Request::get("/api/v1/rules")
        .send()
        .await
        .map_err(|error| error.to_string())?;

    if resp.ok() {
        resp.json::<RulesConfigResponse>()
            .await
            .map_err(|error| error.to_string())
    } else {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        Err(if body.is_empty() {
            format!("HTTP {status}")
        } else {
            body
        })
    }
}

pub async fn put_rules(rules: Vec<RuleModel>) -> Result<RulesConfigResponse, String> {
    let body = serde_json::json!({ "rules": rules });
    let resp = Request::put("/api/v1/rules")
        .header("Content-Type", "application/json")
        .body(serde_json::to_string(&body).unwrap_or_default())
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| error.to_string())?;

    if resp.ok() {
        resp.json::<RulesConfigResponse>()
            .await
            .map_err(|error| error.to_string())
    } else {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        Err(if body.is_empty() {
            format!("HTTP {status}")
        } else {
            body
        })
    }
}
