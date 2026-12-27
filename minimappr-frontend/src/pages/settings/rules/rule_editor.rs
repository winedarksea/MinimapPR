//! The form of one rule and of its actions.

use super::action_suggestions::{CameraActionHint, ACTION_TYPE_LIST_ID, DESTINATION_LIST_ID};
use super::candidate_score::MinCandidateScoreField;
use super::localization_choice::LocalizationChoiceField;
use super::rule_rows::{parse_payload, ActionRow, RuleRow};
use crate::api::{RuleAction, RuleModel};
use crate::components::form_row::FormRow;
use crate::components::number_field::NumberField;
use leptos::prelude::*;

const SCOPES: [(&str, &str); 3] = [("detection", "Detection"), ("track", "Track"), ("transcript", "Transcript")];
const PRIORITIES: [(&str, &str); 3] = [("normal", "Normal"), ("high", "High"), ("critical", "Critical")];

fn parse_csv(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(ToString::to_string)
        .collect()
}

#[component]
pub fn RuleEditor(row: RuleRow, on_remove: Callback<()>) -> impl IntoView {
    let rule = row.rule;
    let is_enabled = move || rule.with(|rule| rule.enabled);
    let add_action = move |_| row.actions.update(|actions| actions.push(ActionRow::new(RuleAction::default())));
    // The server refuses a rule without actions, so the last one stays.
    let remove_action = Callback::new(move |key: u64| {
        row.actions.update(|actions| {
            if actions.len() > 1 {
                actions.retain(|action| action.key != key);
            }
        });
    });

    view! {
        <section class="diag-card rule-card">
            <div class="rule-card-header">
                <label class="rule-enabled-toggle">
                    <input
                        type="checkbox"
                        prop:checked=is_enabled
                        on:change=move |event| {
                            let checked = event_target_checked(&event);
                            rule.update(|rule| rule.enabled = checked);
                        }
                    />
                    <span>{move || if is_enabled() { "Enabled" } else { "Disabled" }}</span>
                </label>
                <button class="btn-sm btn-sm--danger" on:click=move |_| on_remove.run(())>"Remove"</button>
            </div>

            <div class="settings-field-rows">
                <FormRow label="Rule ID">
                    <input
                        type="text"
                        class="settings-field-input"
                        aria-label="Rule ID"
                        prop:value=move || rule.with(|rule| rule.id.clone())
                        on:input=move |event| {
                            let id = event_target_value(&event);
                            rule.update(|rule| rule.id = id);
                        }
                    />
                </FormRow>
                <FormRow label="Scope">
                    <select
                        class="settings-field-input"
                        aria-label="Scope"
                        on:change=move |event| {
                            let scope = event_target_value(&event);
                            rule.update(|rule| rule.scope = scope);
                        }
                    >
                        {SCOPES.map(|(value, name)| view! {
                            <option value=value selected=move || rule.with(|rule| rule.scope == value)>{name}</option>
                        }).into_iter().collect_view()}
                    </select>
                </FormRow>
                <FormRow label="Cooldown seconds">
                    <NumberField draft=row.cooldown_seconds class="settings-field-input" />
                </FormRow>
                <FormRow label="Minimum confidence">
                    <NumberField draft=row.min_confidence class="settings-field-input" placeholder="no minimum" />
                </FormRow>
                <MinCandidateScoreField rule=rule score=row.min_candidate_score />
            </div>

            <div class="rules-section-label">"Match criteria"</div>
            <div class="compact-form-grid rules-condition-grid">
                <ListField rule=rule label="Label categories" list=|rule| &mut rule.when.label_categories />
                <ListField rule=rule label="Labels" list=|rule| &mut rule.when.labels />
                <LocalizationChoiceField rule=rule />
                <ListField rule=rule label="Zone IDs" list=|rule| &mut rule.when.zone_ids />
                <ListField rule=rule label="Track statuses" list=|rule| &mut rule.when.track_statuses />
                <ListField rule=rule label="Source types" list=|rule| &mut rule.when.source_types />
                <ListField rule=rule label="Transcript contains" list=|rule| &mut rule.when.transcript_contains />
            </div>

            <div class="rules-section-row">
                <div class="rules-section-label">"Actions"</div>
                <button class="btn-sm" on:click=add_action>"+ Add action"</button>
            </div>
            <div class="rules-actions">
                <For each=move || row.actions.get() key=|action| action.key let:action>
                    <ActionEditor row=action on_remove=Callback::new(move |()| remove_action.run(action.key)) />
                </For>
            </div>
        </section>
    }
}

/// Shows its own text: rewriting the parsed list into the input would swallow each comma as it is typed.
#[component]
fn ListField(
    rule: RwSignal<RuleModel>,
    label: &'static str,
    list: fn(&mut RuleModel) -> &mut Vec<String>,
) -> impl IntoView {
    let text = RwSignal::new(list(&mut rule.get_untracked()).join(", "));
    view! {
        <label>{label}
            <input
                type="text"
                class="settings-field-input"
                prop:value=move || text.get()
                placeholder="comma-separated"
                on:input=move |event| {
                    text.set(event_target_value(&event));
                    rule.update(|rule| *list(rule) = parse_csv(&text.get_untracked()));
                }
            />
        </label>
    }
}

#[component]
fn ActionEditor(row: ActionRow, on_remove: Callback<()>) -> impl IntoView {
    let action = row.action;
    let payload_problem: RwSignal<Option<String>> = RwSignal::new(None);
    let check_payload = move |_| match row.payload_text.with_untracked(|text| parse_payload(text)) {
        Ok(payload) => {
            payload_problem.set(None);
            action.update(|action| action.payload = payload);
        }
        Err(problem) => payload_problem.set(Some(problem)),
    };

    view! {
        <div class="rule-action-card">
            <div class="compact-form-grid rules-action-grid">
                <label>"Type"
                    <input
                        type="text"
                        list=ACTION_TYPE_LIST_ID
                        class="settings-field-input"
                        prop:value=move || action.with(|action| action.action_type.clone())
                        on:input=move |event| {
                            let action_type = event_target_value(&event);
                            action.update(|action| action.action_type = action_type);
                        }
                    />
                </label>
                <label>"Destination"
                    <input
                        type="text"
                        list=DESTINATION_LIST_ID
                        class="settings-field-input"
                        prop:value=move || action.with(|action| action.destination.clone())
                        on:input=move |event| {
                            let destination = event_target_value(&event);
                            action.update(|action| action.destination = destination);
                        }
                    />
                </label>
                <label>"Priority"
                    <select
                        class="settings-field-input"
                        on:change=move |event| {
                            let priority = event_target_value(&event);
                            action.update(|action| action.priority = priority);
                        }
                    >
                        {PRIORITIES.map(|(value, name)| view! {
                            <option value=value selected=move || action.with(|action| action.priority == value)>{name}</option>
                        }).into_iter().collect_view()}
                    </select>
                </label>
                <button class="btn-sm btn-sm--danger" on:click=move |_| on_remove.run(())>"Remove action"</button>
            </div>
            <CameraActionHint action=action />
            <label class="rules-payload-label">"Payload JSON"
                <textarea
                    class="settings-field-textarea rules-payload-editor"
                    spellcheck="false"
                    prop:value=move || row.payload_text.get()
                    on:input=move |event| row.payload_text.set(event_target_value(&event))
                    on:change=check_payload
                />
                {move || payload_problem.get().map(|problem| view! {
                    <small class="number-field-error" role="alert">{problem}</small>
                })}
            </label>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_csv_discards_empty_items() {
        assert_eq!(parse_csv(" bird, , drone "), vec!["bird", "drone"]);
    }
}
