//! Safety limits of a node that can move or act.

use super::node_detail_store::{node_url, BlockError, BlockSave};
use crate::api::readable_refusal;
use crate::components::draft::{number_text, values_to_send, Draft, NumberDraft};
use crate::components::number_field::NumberField;
use crate::components::number_rules::{json_number, NumberRules};
use gloo_net::http::Request;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde::Deserialize;
use serde_json::{json, Value};

/// Blank means the server's default, which is not the same as 0 (no limit).
const MIN_ACTION_INTERVAL: NumberRules = NumberRules::optional().at_least(0.0);

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
struct SafetyConfig {
    #[serde(default)]
    require_arm_for_action: bool,
    #[serde(default)]
    min_action_interval_seconds: Option<f64>,
    /// Not edited here, but a save replaces the whole block.
    #[serde(default)]
    no_go_zone_ids: Vec<String>,
}

fn safety_body(require_arm: bool, min_interval: Option<f64>, no_go_zone_ids: &[String]) -> Value {
    json!({
        "require_arm_for_action": require_arm,
        "min_action_interval_seconds": min_interval.map(json_number),
        "no_go_zone_ids": no_go_zone_ids,
    })
}

async fn fetch_safety(node_id: &str) -> Result<SafetyConfig, String> {
    let answer = Request::get(&format!("{}/safety", node_url(node_id)))
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if !answer.ok() {
        return Err(format!("HTTP {}", answer.status()));
    }
    answer.json::<SafetyConfig>().await.map_err(|error| error.to_string())
}

async fn patch_safety(node_id: &str, body: &Value) -> Result<SafetyConfig, String> {
    let answer = Request::patch(&format!("{}/safety", node_url(node_id)))
        .header("Content-Type", "application/json")
        .body(body.to_string())
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| format!("Not saved. {error}"))?;
    if !answer.ok() {
        let reason = answer.text().await.unwrap_or_default();
        return Err(format!("Not saved. {}", readable_refusal(&reason)));
    }
    answer
        .json::<SafetyConfig>()
        .await
        .map_err(|error| format!("Saved, but the answer is unreadable: {error}"))
}

#[component]
pub fn SafetySection(node_id: String) -> impl IntoView {
    let stored: RwSignal<Option<SafetyConfig>> = RwSignal::new(None);
    let load_error: RwSignal<Option<String>> = RwSignal::new(None);
    let is_loaded = Memo::new(move |_| stored.with(Option::is_some));
    let id = StoredValue::new(node_id);
    let load = move || {
        load_error.set(None);
        spawn_local(async move {
            let Some(node_id) = id.try_get_value() else { return };
            match fetch_safety(&node_id).await {
                Ok(safety) => {
                    let _ = stored.try_set(Some(safety));
                }
                Err(reason) => {
                    let _ = load_error.try_set(Some(format!("Could not load the safety settings: {reason}")));
                }
            }
        });
    };
    load();

    view! {
        <section class="node-section-card">
            <h3 class="node-section-title">"Safety"</h3>
            // No form before the load: saving one with made-up values would lift the
            // real limits and forget the no-go zones.
            {move || if is_loaded.get() {
                view! { <SafetyForm node_id=id.get_value() stored=stored /> }.into_any()
            } else if let Some(problem) = load_error.get() {
                view! {
                    <p class="daily-error" role="alert">{problem}</p>
                    <button class="btn-sm" on:click=move |_| load()>"Try again"</button>
                }.into_any()
            } else {
                view! { <p class="muted">"Loading…"</p> }.into_any()
            }}
        </section>
    }
}

#[component]
fn SafetyForm(node_id: String, stored: RwSignal<Option<SafetyConfig>>) -> impl IntoView {
    let require_arm = Draft::of(Signal::derive(move || {
        stored.with(|safety| safety.as_ref().is_some_and(|safety| safety.require_arm_for_action))
    }));
    let min_interval = NumberDraft::of(
        "Min action interval (s)",
        MIN_ACTION_INTERVAL,
        Signal::derive(move || {
            number_text(stored.with(|safety| safety.as_ref().and_then(|safety| safety.min_action_interval_seconds)))
        }),
    );
    let save = BlockSave::new();
    let was_saved = RwSignal::new(false);
    let save_safety = move |_| {
        was_saved.set(false);
        let interval = match values_to_send([min_interval]) {
            Ok([interval]) => interval,
            Err(problem) => return save.error.set(Some(problem)),
        };
        let sent_arm = require_arm.get_untracked();
        let sent_interval = min_interval.text().get_untracked();
        let no_go_zone_ids =
            stored.with_untracked(|safety| safety.as_ref().map(|safety| safety.no_go_zone_ids.clone())).unwrap_or_default();
        let body = safety_body(sent_arm, interval, &no_go_zone_ids);
        let node_id = node_id.clone();
        let request = async move {
            let safety = patch_safety(&node_id, &body).await?;
            let _ = stored.try_set(Some(safety));
            Ok(())
        };
        save.run(request, move || {
            require_arm.saved(&sent_arm);
            min_interval.text().saved(&sent_interval);
            let _ = was_saved.try_set(true);
        });
    };

    view! {
        <label class="node-checkbox">
            <input type="checkbox" prop:checked=move || require_arm.get()
                on:change=move |ev| require_arm.change(event_target_checked(&ev)) />
            "Require arm before actions"
        </label>
        <label class="node-inline-field">
            "Min action interval (s)"
            <NumberField draft=min_interval placeholder="default" />
        </label>
        <div class="node-field-actions">
            <button class="btn-sm btn-primary" disabled=move || save.is_saving.get() on:click=save_safety>"Save safety"</button>
            {move || was_saved.get().then(|| view! { <span class="muted">"Saved"</span> })}
        </div>
        <BlockError save=save />
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blank_interval_is_null_and_zero_is_zero() {
        let zones = ["yard".to_string()];
        assert_eq!(
            safety_body(true, MIN_ACTION_INTERVAL.parse("").unwrap(), &zones),
            json!({"require_arm_for_action": true, "min_action_interval_seconds": null, "no_go_zone_ids": ["yard"]})
        );
        assert_eq!(safety_body(false, MIN_ACTION_INTERVAL.parse("0").unwrap(), &[])["min_action_interval_seconds"], 0);
        assert!(MIN_ACTION_INTERVAL.parse("abc").is_err());
    }
}
