use crate::api::{get_rules, put_rules, readable_refusal, RuleCondition, RuleModel, RulesConfigResponse};
use crate::components::draft::{not_saved, Draft};
use leptos::prelude::*;
use leptos::task::spawn_local;

mod action_suggestions;
mod candidate_score;
mod localization_choice;
mod rule_editor;
mod rule_rows;
use action_suggestions::RuleActionSuggestions;
use candidate_score::{candidate_score_error, names_coyotes};
use rule_editor::RuleEditor;
use rule_rows::{rows_of, rules_to_send, RuleRow};

/// What a new rule starts with; shown in its form.
const NEW_RULE_MIN_CONFIDENCE: f64 = 0.5;

fn pretty_rules_payload(rules: &[RuleModel]) -> String {
    serde_json::to_string_pretty(&serde_json::json!({ "rules": rules }))
        .unwrap_or_else(|_| "{\"rules\":[]}".to_string())
}

fn next_rule_id(existing_ids: &[String]) -> String {
    let mut index = existing_ids.len() + 1;
    loop {
        let candidate = format!("rule_{index}");
        if !existing_ids.contains(&candidate) {
            return candidate;
        }
        index += 1;
    }
}

fn parse_raw_rules_config(raw_json: &str) -> Result<Vec<RuleModel>, String> {
    let value = serde_json::from_str::<serde_json::Value>(raw_json)
        .map_err(|error| format!("Rules JSON is invalid: {error}"))?;
    let rules_value = if value.is_array() {
        value
    } else {
        value.get("rules").cloned().ok_or_else(|| {
            "Rules JSON must be an array or an object with a rules array".to_string()
        })?
    };
    let rules = serde_json::from_value::<Vec<RuleModel>>(rules_value)
        .map_err(|error| format!("Rules JSON does not match the rules schema: {error}"))?;
    validate_and_normalize_rules(&rules)
}

fn validate_and_normalize_rules(input_rules: &[RuleModel]) -> Result<Vec<RuleModel>, String> {
    let mut normalized = Vec::with_capacity(input_rules.len());
    for (index, input_rule) in input_rules.iter().enumerate() {
        let mut rule = input_rule.clone();
        rule.id = rule.id.trim().to_string();
        if rule.id.is_empty() {
            return Err(format!("Rule {} needs an id", index + 1));
        }
        rule.scope = rule.scope.trim().to_lowercase();
        if rule.scope != "detection" && rule.scope != "track" && rule.scope != "transcript" {
            return Err(format!(
                "Rule {} scope must be detection, track, or transcript",
                rule.id
            ));
        }
        if rule.cooldown_seconds < 0.0 {
            return Err(format!("Rule {} cooldown cannot be negative", rule.id));
        }
        if let Some(min_confidence) = rule.when.min_confidence {
            if !(0.0..=1.0).contains(&min_confidence) {
                return Err(format!(
                    "Rule {} minimum confidence must be between 0 and 1",
                    rule.id
                ));
            }
        }
        if !names_coyotes(&rule) {
            // Its field is hidden then, so nobody could clear it.
            rule.when.min_candidate_score = None;
        }
        if let Some(message) = candidate_score_error(&rule) {
            return Err(message);
        }
        if rule.actions.is_empty() {
            return Err(format!("Rule {} needs at least one action", rule.id));
        }
        for action in &mut rule.actions {
            action.action_type = action.action_type.trim().to_lowercase();
            if action.action_type.is_empty() {
                action.action_type = "alert".to_string();
            }
            action.destination = action.destination.trim().to_lowercase();
            if action.destination.is_empty() {
                action.destination = "cop".to_string();
            }
            action.priority = action.priority.trim().to_lowercase();
            if action.priority.is_empty() {
                action.priority = "normal".to_string();
            }
            if !action.payload.is_object() {
                return Err(format!(
                    "Rule {} action payload must be a JSON object",
                    rule.id
                ));
            }
        }
        normalized.push(rule);
    }
    Ok(normalized)
}

#[component]
pub fn RulesView() -> impl IntoView {
    // `None` until the rules were loaded: saving an empty list would delete them all.
    let stored: RwSignal<Option<RulesConfigResponse>> = RwSignal::new(None);
    let rows: RwSignal<Vec<RuleRow>> = RwSignal::new(Vec::new());
    let raw_json: Draft<String> = Draft::of(Signal::derive(move || {
        stored.with(|stored| stored.as_ref().map(|stored| pretty_rules_payload(&stored.rules)).unwrap_or_default())
    }));
    let is_loaded = Memo::new(move |_| stored.with(Option::is_some));
    let loading = RwSignal::new(false);
    let saving = RwSignal::new(false);
    let error: RwSignal<Option<String>> = RwSignal::new(None);
    let notice: RwSignal<Option<String>> = RwSignal::new(None);
    let is_busy = move || loading.get() || saving.get();
    let is_locked = move || is_busy() || !is_loaded.get();

    let load_rules = move || {
        loading.set(true);
        error.set(None);
        notice.set(None);
        spawn_local(async move {
            match get_rules().await {
                Ok(response) => {
                    if stored.is_disposed() {
                        return; // The page was left.
                    }
                    rows.set(rows_of(response.rules.clone()));
                    stored.set(Some(response));
                }
                Err(reason) => {
                    let problem = format!("Could not load the rules: {}", readable_refusal(&reason));
                    let _ = error.try_set(Some(problem));
                }
            }
            let _ = loading.try_set(false);
        });
    };
    load_rules();

    // `show_answer` decides what of the form the server's answer replaces.
    let send = move |rules: Vec<RuleModel>, done: &'static str, show_answer: Box<dyn FnOnce(&RulesConfigResponse)>| {
        saving.set(true);
        spawn_local(async move {
            match put_rules(rules).await {
                Ok(response) => {
                    if stored.is_disposed() {
                        return;
                    }
                    show_answer(&response);
                    stored.set(Some(response));
                    notice.set(Some(done.to_string()));
                }
                Err(reason) => {
                    let _ = error.try_set(Some(not_saved(&[readable_refusal(&reason)])));
                }
            }
            let _ = saving.try_set(false);
        });
    };

    let save_structured = move |_| {
        error.set(None);
        notice.set(None);
        let typed = match rules_to_send(&rows.get_untracked()) {
            Ok(typed) => typed,
            Err(problem) => return error.set(Some(problem)),
        };
        match validate_and_normalize_rules(&typed) {
            Ok(rules) => send(rules, "Rules saved", Box::new(move |response| {
                // Typing that went on during the save stays.
                if rules_to_send(&rows.get_untracked()).as_ref() == Ok(&typed) {
                    rows.set(rows_of(response.rules.clone()));
                }
            })),
            Err(problem) => error.set(Some(not_saved(&[problem]))),
        }
    };

    let save_raw = move |_| {
        error.set(None);
        notice.set(None);
        let typed = raw_json.get_untracked();
        match parse_raw_rules_config(&typed) {
            Ok(rules) => send(rules, "Rules saved from raw JSON", Box::new(move |response| {
                raw_json.saved(&typed);
                rows.set(rows_of(response.rules.clone()));
            })),
            Err(problem) => error.set(Some(not_saved(&[problem]))),
        }
    };

    let add_rule = move |_| {
        rows.update(|rows| {
            let ids: Vec<String> = rows.iter().map(|row| row.rule.with_untracked(|rule| rule.id.clone())).collect();
            rows.push(RuleRow::new(RuleModel {
                id: next_rule_id(&ids),
                when: RuleCondition { min_confidence: Some(NEW_RULE_MIN_CONFIDENCE), ..RuleCondition::default() },
                ..RuleModel::default()
            }));
        });
    };

    let refresh_raw_from_form = move |_| {
        error.set(None);
        match rules_to_send(&rows.get_untracked()) {
            Ok(rules) => raw_json.change(pretty_rules_payload(&rules)),
            Err(problem) => error.set(Some(problem)),
        }
    };

    view! {
        <div class="settings-page rules-page">
            <RuleActionSuggestions />
            <div class="rules-header">
                <div>
                    <h2 style="margin:0">"Rules"</h2>
                    <p class="muted" style="font-size:0.85rem">
                        "Configure detection and track automation without touching the audio path."
                    </p>
                </div>
                {move || stored.get().map(|stored| view! {
                    <div class="rules-meta">
                        <span class="tone-badge neutral">{stored.source}</span>
                        <span class="muted rules-path">{stored.path}</span>
                    </div>
                })}
            </div>

            <div class="pipeline-save-row rules-toolbar">
                <button class="btn-primary" disabled=is_locked on:click=save_structured>
                    {move || if saving.get() { "Saving..." } else { "Save rules" }}
                </button>
                <button class="btn-sm" disabled=is_locked on:click=add_rule>"+ Add rule"</button>
                <button class="btn-sm" disabled=is_busy on:click=move |_| load_rules()>"Reload"</button>
                {move || error.get().map(|message| view! { <span class="daily-error" role="alert">{message}</span> })}
                {move || notice.get().map(|message| view! { <span class="tone-badge ok">{message}</span> })}
            </div>

            {move || (!is_loaded.get() && loading.get()).then(|| view! {
                <div class="empty-state"><p>"Loading rules..."</p></div>
            })}
            {move || (is_loaded.get() && rows.with(Vec::is_empty)).then(|| view! {
                <div class="empty-state"><p>"No rules configured."</p></div>
            })}
            <div class="rules-grid">
                <For each=move || rows.get() key=|row| row.key let:row>
                    <RuleEditor
                        row=row
                        on_remove=Callback::new(move |()| rows.update(|rows| rows.retain(|other| other.key != row.key)))
                    />
                </For>
            </div>

            <details class="diag-card rules-raw-panel">
                <summary>"Raw JSON"</summary>
                <textarea
                    class="settings-field-textarea rules-json-editor"
                    spellcheck="false"
                    aria-label="Rules as raw JSON"
                    prop:value=move || raw_json.get()
                    on:input=move |event| raw_json.change(event_target_value(&event))
                />
                <div class="pipeline-save-row">
                    <button class="btn-sm" disabled=is_locked on:click=refresh_raw_from_form>"Refresh from form"</button>
                    <button class="btn-primary" disabled=is_locked on:click=save_raw>"Save raw JSON"</button>
                </div>
            </details>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_raw_rules_accepts_array_or_object() {
        let object_rules = parse_raw_rules_config(
            r#"{"rules":[{"id":"security","when":{"min_confidence":0.4},"actions":[{"type":"alert"}]}]}"#,
        )
        .unwrap();
        let array_rules = parse_raw_rules_config(
            r#"[{"id":"security","when":{"label_categories":["security"]},"actions":[{"type":"alert"}]}]"#,
        )
        .unwrap();
        assert_eq!(object_rules[0].id, "security");
        assert_eq!(array_rules[0].actions[0].destination, "cop");
    }

    #[test]
    fn validation_rejects_invalid_confidence() {
        let mut rule = RuleModel {
            id: "bad_confidence".to_string(),
            ..RuleModel::default()
        };
        rule.when.min_confidence = Some(1.1);
        assert!(validate_and_normalize_rules(&[rule]).is_err());
    }
}
