//! The rows of the configuration page. Each registers itself in its form, so that a
//! key is written once, next to the words that explain it.

use super::config_form::ConfigForm;
use crate::components::number_field::NumberField;
use crate::components::number_rules::NumberRules;
use crate::state::ConfigSnapshot;
use leptos::prelude::*;

/// The key stays visible: config.yml, the API and the documentation use it.
#[component]
fn ConfigLabel(label: &'static str, setting: &'static str) -> impl IntoView {
    view! { <label>{label}<small class="config-key">{setting}</small></label> }
}

#[component]
pub fn ConfigNumber(
    form: ConfigForm,
    setting: &'static str,
    label: &'static str,
    rules: NumberRules,
    read: fn(&ConfigSnapshot) -> f64,
) -> impl IntoView {
    let draft = form.number(setting, label, rules, read);
    view! {
        <div class="config-field">
            <ConfigLabel label setting />
            <NumberField draft=draft />
        </div>
    }
}

/// Stored in seconds, shown and typed in days.
#[component]
pub fn ConfigDays(
    form: ConfigForm,
    setting: &'static str,
    label: &'static str,
    read_seconds: fn(&ConfigSnapshot) -> f64,
) -> impl IntoView {
    let draft = form.days(setting, label, read_seconds);
    view! {
        <div class="config-field">
            <ConfigLabel label setting />
            <NumberField draft=draft />
        </div>
    }
}

/// A retention control carries its data scope beside the number so operators
/// do not have to infer whether a value deletes audio or lightweight history.
#[component]
pub fn RetentionField(
    form: ConfigForm,
    setting: &'static str,
    label: &'static str,
    description: &'static str,
    read_seconds: fn(&ConfigSnapshot) -> f64,
) -> impl IntoView {
    let draft = form.days(setting, label, read_seconds);
    view! {
        <div class="retention-field">
            <label>
                <span class="retention-field-title">{label}</span>
                <span class="retention-field-description">{description}</span>
                <small class="config-key">{setting}</small>
            </label>
            <div class="retention-input-wrap">
                <NumberField draft=draft />
                <span aria-hidden="true">"days"</span>
            </div>
        </div>
    }
}

#[component]
pub fn ConfigFlag(
    form: ConfigForm,
    setting: &'static str,
    label: &'static str,
    read: fn(&ConfigSnapshot) -> bool,
) -> impl IntoView {
    let draft = form.flag(setting, read);
    view! {
        <div class="config-field">
            <ConfigLabel label setting />
            <input
                type="checkbox"
                aria-label=label
                prop:checked=move || draft.get()
                on:change=move |event| draft.change(event_target_checked(&event))
            />
        </div>
    }
}

#[component]
pub fn ConfigSelect(
    form: ConfigForm,
    setting: &'static str,
    label: &'static str,
    options: &'static [&'static str],
    read: fn(&ConfigSnapshot) -> String,
) -> impl IntoView {
    let draft = form.text(setting, read);
    view! {
        <div class="config-field">
            <ConfigLabel label setting />
            <select aria-label=label on:change=move |event| draft.change(event_target_value(&event))>
                {options.iter().map(|&option| view! {
                    <option value=option selected=move || draft.get() == option>{option}</option>
                }).collect_view()}
            </select>
        </div>
    }
}
