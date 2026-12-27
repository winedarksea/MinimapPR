//! The node shown on the detail page: loading it, and saving parts of it.
//!
//! The sections stay mounted while this changes, so saving one of them does not
//! erase what was typed in the others.

use super::patch_node;
use crate::api::readable_refusal;
use crate::url_encoding::encode_uri_component_pure;
use gloo_net::http::Request;
use leptos::prelude::*;
use serde::Deserialize;

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
pub struct Orientation {
    #[serde(default)]
    pub yaw_deg: f64,
    #[serde(default)]
    pub pitch_deg: f64,
    #[serde(default)]
    pub roll_deg: f64,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct PtzStatus {
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub armed: bool,
    pub failure_reason: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct PositionEstimator {
    #[serde(default)]
    pub effective_filter: Option<String>,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub sample_count: u64,
    #[serde(default)]
    pub horizontal_std_m: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct NodeDetail {
    #[serde(alias = "node_id")]
    pub id: String,
    #[serde(default)]
    pub node_type: Option<String>,
    #[serde(default, alias = "health_status")]
    pub health: Option<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub position_m: Option<Vec<f64>>,
    #[serde(default)]
    pub reported_position_m: Option<Vec<f64>>,
    #[serde(default)]
    pub mobility: Option<String>,
    #[serde(default)]
    pub position_filter: Option<String>,
    #[serde(default)]
    pub effective_position_filter: Option<String>,
    #[serde(default)]
    pub position_estimator: Option<PositionEstimator>,
    #[serde(default)]
    pub orientation: Option<Orientation>,
    #[serde(default)]
    pub reported_orientation: Option<Orientation>,
    #[serde(default)]
    pub overrides: serde_json::Value,
    #[serde(default)]
    pub capability_config: serde_json::Value,
    #[serde(default)]
    pub permissions: serde_json::Value,
    #[serde(default)]
    pub firmware_version: Option<String>,
    #[serde(default)]
    pub bit_failure_codes: Option<Vec<String>>,
    #[serde(default)]
    pub ptz_status: Option<PtzStatus>,
}

impl NodeDetail {
    pub fn has_capability(&self, capability: &str) -> bool {
        self.capabilities.iter().any(|item| item == capability)
    }

    pub fn override_pinned(&self, key: &str) -> bool {
        self.overrides.as_object().is_some_and(|overrides| overrides.contains_key(key))
    }
}

pub fn node_url(node_id: &str) -> String {
    format!("/api/v1/nodes/{}", encode_uri_component_pure(node_id))
}

async fn fetch_node(node_id: &str) -> Result<NodeDetail, String> {
    let answer = Request::get(&node_url(node_id)).send().await.map_err(|error| error.to_string())?;
    if !answer.ok() {
        return Err(format!("HTTP {}", answer.status()));
    }
    answer.json::<NodeDetail>().await.map_err(|error| error.to_string())
}

#[derive(Clone, Copy)]
pub struct NodeDetailStore {
    /// The node of the address; the loaded one can still be missing.
    node_id: Memo<String>,
    loaded: RwSignal<Option<NodeDetail>>,
    load_error: RwSignal<Option<String>>,
}

impl NodeDetailStore {
    pub fn new(node_id: Memo<String>) -> Self {
        Self { node_id, loaded: RwSignal::new(None), load_error: RwSignal::new(None) }
    }

    /// For another address: never show, or save to, the node before it.
    pub fn clear(self) {
        self.loaded.set(None);
        self.load_error.set(None);
    }

    pub fn loaded_id(self) -> Memo<Option<String>> {
        Memo::new(move |_| self.loaded.with(|node| node.as_ref().map(|node| node.id.clone())))
    }

    pub fn load_error(self) -> Option<String> {
        self.load_error.get()
    }

    pub fn track(self) {
        self.loaded.track();
    }

    /// A part of the loaded node. Sections only exist while there is one.
    pub fn part<T>(self, read: impl Fn(&NodeDetail) -> T + Send + Sync + 'static) -> Signal<T>
    where
        T: Clone + Default + PartialEq + Send + Sync + 'static,
    {
        Memo::new(move |_| self.loaded.with(|node| node.as_ref().map(&read).unwrap_or_default())).into()
    }

    pub async fn reload(self, node_id: String) -> Result<(), String> {
        let outcome = fetch_node(&node_id).await;
        if self.node_id.try_get_untracked().as_ref() != Some(&node_id) {
            return Ok(()); // Another node was opened meanwhile, or the page was left.
        }
        match outcome {
            Ok(node) => {
                self.loaded.set(Some(node));
                self.load_error.set(None);
                Ok(())
            }
            Err(reason) => {
                self.load_error.set(Some(format!("Could not load this node: {reason}")));
                Err(reason)
            }
        }
    }

    /// Reload after a change the server has accepted.
    pub async fn show_saved(self, node_id: String) -> Result<(), String> {
        self.reload(node_id)
            .await
            .map_err(|reason| format!("Saved, but the page could not be refreshed: {reason}"))
    }

    pub async fn save(self, node_id: String, changes: serde_json::Value) -> Result<(), String> {
        patch_node(&node_id, changes)
            .await
            .map_err(|reason| format!("Not saved. {}", readable_refusal(&reason)))?;
        self.show_saved(node_id).await
    }

    /// The stored camera settings as they are now: calibration changes them while the page is open.
    pub async fn fetch_capability_config(self, node_id: &str) -> Result<serde_json::Value, String> {
        fetch_node(node_id).await.map(|node| node.capability_config)
    }
}

/// The save button state and message of one block of the page.
#[derive(Clone, Copy)]
pub struct BlockSave {
    pub is_saving: RwSignal<bool>,
    pub error: RwSignal<Option<String>>,
}

impl BlockSave {
    pub fn new() -> Self {
        Self { is_saving: RwSignal::new(false), error: RwSignal::new(None) }
    }

    /// Runs `save`, then `when_saved`; a problem is shown and changes nothing else.
    pub fn run(
        self,
        save: impl std::future::Future<Output = Result<(), String>> + 'static,
        when_saved: impl FnOnce() + 'static,
    ) {
        self.error.set(None);
        self.is_saving.set(true);
        leptos::task::spawn_local(async move {
            match save.await {
                Ok(()) => when_saved(),
                Err(problem) => {
                    let _ = self.error.try_set(Some(problem));
                }
            }
            let _ = self.is_saving.try_set(false);
        });
    }
}

#[component]
pub fn BlockError(save: BlockSave) -> impl IntoView {
    move || save.error.get().map(|problem| view! { <p class="daily-error" role="alert">{problem}</p> })
}
