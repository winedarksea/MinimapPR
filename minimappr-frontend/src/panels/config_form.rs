//! A form over some keys of the server configuration, saved together.
//!
//! Only changed fields are sent: an untouched one may show a value another person
//! has changed since, and sending it would also pin it as an override.

use super::restart_notice::RestartNotice;
use crate::api::{patch_config, readable_refusal_without_secrets, ConfigSaveProblem};
use crate::components::draft::{not_saved, Draft, NumberDraft};
use crate::components::number_field::NumberField;
use crate::components::number_rules::{json_number, NumberRules};
use crate::state::{AppState, ConfigSnapshot, PolledFeed};
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde_json::Value;

const SECONDS_PER_DAY: f64 = 86_400.0;
/// What the server sends in place of a stored secret, and ignores when it comes back.
const STORED_SECRET_MASK: &str = "***";
const SAVED_BUT_UNREADABLE: &str = "Saved, but the server's answer could not be read. Reload the page.";

#[derive(Clone, Copy)]
enum FieldDraft {
    Number(NumberDraft),
    /// Typed in days, stored in seconds.
    Days(NumberDraft),
    Flag(Draft<bool>),
    Text(Draft<String>),
    /// As `Text`, but never repeated in a message.
    Secret(Draft<String>),
}

/// What one save sends of a field, kept to recognize typing that went on meanwhile.
enum SentDraft {
    Text(Draft<String>, String),
    Flag(Draft<bool>, bool),
}

impl FieldDraft {
    fn is_changed(self) -> bool {
        match self {
            Self::Number(number) | Self::Days(number) => number.is_changed(),
            Self::Flag(flag) => flag.is_changed(),
            Self::Text(text) | Self::Secret(text) => text.is_changed(),
        }
    }

    fn is_changed_untracked(self) -> bool {
        match self {
            Self::Number(number) | Self::Days(number) => number.text().is_changed_untracked(),
            Self::Flag(flag) => flag.is_changed_untracked(),
            Self::Text(text) | Self::Secret(text) => text.is_changed_untracked(),
        }
    }

    fn value_to_send(self) -> Result<Value, String> {
        match self {
            Self::Number(number) => number.value_to_send().map(|value| value.map_or(Value::Null, json_number)),
            Self::Days(number) => match number.value_to_send()? {
                Some(days) => whole_seconds(days)
                    .map(json_number)
                    .ok_or_else(|| format!("{}: is too large", number.label)),
                None => Ok(Value::Null),
            },
            Self::Flag(flag) => Ok(Value::Bool(flag.get_untracked())),
            Self::Text(text) => Ok(Value::String(text.get_untracked().trim().to_string())),
            // Untrimmed: a password may end in a space.
            Self::Secret(text) => Ok(Value::String(text.get_untracked())),
        }
    }

    fn sent(self) -> SentDraft {
        match self {
            Self::Number(number) | Self::Days(number) => {
                SentDraft::Text(number.text(), number.text().get_untracked())
            }
            Self::Flag(flag) => SentDraft::Flag(flag, flag.get_untracked()),
            Self::Text(text) | Self::Secret(text) => SentDraft::Text(text, text.get_untracked()),
        }
    }
}

impl SentDraft {
    fn saved(self) {
        match self {
            Self::Text(draft, text) => draft.saved(&text),
            Self::Flag(draft, flag) => draft.saved(&flag),
        }
    }
}

/// The server keeps retention in whole seconds, and 1.1 days times 86400 is not whole in
/// floating point. `None` when the product is not a number JSON can carry.
fn whole_seconds(days: f64) -> Option<f64> {
    let seconds = (days * SECONDS_PER_DAY).round();
    seconds.is_finite().then_some(seconds)
}

#[derive(Clone, Copy)]
pub struct ConfigForm {
    state: StoredValue<AppState>,
    restart_notice: RestartNotice,
    fields: StoredValue<Vec<(&'static str, FieldDraft)>>,
    is_saving: RwSignal<bool>,
    was_saved: RwSignal<bool>,
    error: RwSignal<Option<String>>,
}

impl ConfigForm {
    pub fn new() -> Self {
        Self {
            state: StoredValue::new(use_context::<AppState>().expect("AppState")),
            restart_notice: use_context::<RestartNotice>().expect("RestartNotice from the settings layout"),
            fields: StoredValue::new(Vec::new()),
            is_saving: RwSignal::new(false),
            was_saved: RwSignal::new(false),
            error: RwSignal::new(None),
        }
    }

    fn stored<T>(self, read: impl Fn(&ConfigSnapshot) -> T + Send + Sync + 'static) -> Signal<T>
    where
        T: Clone + Default + PartialEq + Send + Sync + 'static,
    {
        let config = self.state.with_value(|state| state.config);
        // The default is never seen: forms are shown once the configuration is loaded.
        Memo::new(move |_| config.with(|config| config.as_ref().map(&read).unwrap_or_default())).into()
    }

    fn add(self, key: &'static str, field: FieldDraft) {
        self.fields.update_value(|fields| fields.push((key, field)));
    }

    pub fn number(
        self,
        key: &'static str,
        label: &'static str,
        rules: NumberRules,
        read: fn(&ConfigSnapshot) -> f64,
    ) -> NumberDraft {
        let draft = NumberDraft::of(label, rules, self.stored(move |config| read(config).to_string()));
        self.add(key, FieldDraft::Number(draft));
        draft
    }

    pub fn days(self, key: &'static str, label: &'static str, read_seconds: fn(&ConfigSnapshot) -> f64) -> NumberDraft {
        let rules = NumberRules::required().above(0.0);
        let stored = self.stored(move |config| (read_seconds(config) / SECONDS_PER_DAY).to_string());
        let draft = NumberDraft::of(label, rules, stored);
        self.add(key, FieldDraft::Days(draft));
        draft
    }

    pub fn flag(self, key: &'static str, read: fn(&ConfigSnapshot) -> bool) -> Draft<bool> {
        let draft = Draft::of(self.stored(read));
        self.add(key, FieldDraft::Flag(draft));
        draft
    }

    pub fn text(self, key: &'static str, read: fn(&ConfigSnapshot) -> String) -> Draft<String> {
        let draft = Draft::of(self.stored(read));
        self.add(key, FieldDraft::Text(draft));
        draft
    }

    pub fn secret(self, key: &'static str, read: fn(&ConfigSnapshot) -> String) -> Draft<String> {
        let draft = Draft::of(self.stored(read));
        self.add(key, FieldDraft::Secret(draft));
        draft
    }

    pub fn is_changed(self) -> bool {
        // Not short-circuited: every field has to be tracked.
        self.fields.with_value(|fields| fields.iter().filter(|(_, field)| field.is_changed()).count() > 0)
    }

    pub fn refuse(self, problem: &str) {
        self.was_saved.set(false);
        self.error.set(Some(not_saved(&[problem.to_string()])));
    }

    pub fn save(self) {
        if self.is_saving.get_untracked() {
            return;
        }
        self.was_saved.set(false);
        self.error.set(None);

        let mut body = serde_json::Map::new();
        let mut sent = Vec::new();
        let mut secrets = Vec::new();
        let mut problems = Vec::new();
        for (key, field) in self.fields.get_value() {
            if !field.is_changed_untracked() {
                continue;
            }
            match field.value_to_send() {
                Ok(value) => {
                    if let FieldDraft::Secret(secret) = field {
                        secrets.push(secret.get_untracked());
                    }
                    body.insert(key.to_string(), value);
                    sent.push(field.sent());
                }
                Err(problem) => problems.push(problem),
            }
        }
        if !problems.is_empty() {
            self.error.set(Some(not_saved(&problems)));
            return;
        }
        if body.is_empty() {
            return;
        }

        let saved_keys: Vec<String> = body.keys().cloned().collect();
        let config = self.state.with_value(|state| state.config);
        self.is_saving.set(true);
        spawn_local(async move {
            match patch_config(Value::Object(body)).await {
                Ok(snapshot) => {
                    let restart_required = snapshot.restart_required.clone();
                    config.set(Some(snapshot));
                    sent.into_iter().for_each(SentDraft::saved);
                    let _ = self.was_saved.try_set(true);
                    let _ = self.is_saving.try_set(false);
                    self.restart_notice.settings_saved(saved_keys, restart_required).await;
                }
                Err(problem) => {
                    let text = match problem {
                        ConfigSaveProblem::Refused(reason) => {
                            not_saved(&[readable_refusal_without_secrets(&reason, &secrets)])
                        }
                        ConfigSaveProblem::SavedWithUnreadableAnswer => SAVED_BUT_UNREADABLE.to_string(),
                    };
                    let _ = self.error.try_set(Some(text));
                    let _ = self.is_saving.try_set(false);
                }
            }
        });
    }
}

/// Shows its form once there are stored values to show; an unloaded configuration
/// must not look like a default one.
#[component]
pub fn WhenConfigLoaded(children: ChildrenFn) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let config = state.config;
    let is_loaded = Memo::new(move |_| config.with(Option::is_some));
    let health = state.feed_health.of(PolledFeed::Config);
    let missing_text = move || match health.with(|health| health.last_error.clone()) {
        Some(reason) => format!("Could not load the configuration: {reason}. Trying again."),
        None => "Loading config…".to_string(),
    };
    view! {
        <Show when=move || is_loaded.get() fallback=move || view! { <div class="empty-state">{missing_text}</div> }>
            {children()}
        </Show>
    }
}

#[component]
pub fn ConfigFormFooter(form: ConfigForm, #[prop(optional)] on_save: Option<Callback<()>>) -> impl IntoView {
    let save = move |_| match on_save {
        Some(on_save) => on_save.run(()),
        None => form.save(),
    };
    view! {
        <div class="config-group-footer">
            <button class="btn-save" disabled=move || !form.is_changed() || form.is_saving.get() on:click=save>
                {move || if form.is_saving.get() { "Saving…" } else { "Save" }}
            </button>
            {move || form.error.get().map(|error| view! { <span class="save-error" role="alert">{error}</span> })}
            {move || (form.was_saved.get() && !form.is_changed()).then(|| view! { <span class="save-ok">"Saved ✓"</span> })}
        </div>
    }
}

#[component]
pub fn ConfigNumber(draft: NumberDraft) -> impl IntoView {
    view! {
        <div class="config-field">
            <label>{draft.label}</label>
            <NumberField draft=draft />
        </div>
    }
}

#[component]
pub fn ConfigFlag(label: &'static str, draft: Draft<bool>) -> impl IntoView {
    view! {
        <div class="config-field">
            <label>{label}</label>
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
pub fn ConfigSelect(label: &'static str, draft: Draft<String>, options: &'static [&'static str]) -> impl IntoView {
    view! {
        <div class="config-field">
            <label>{label}</label>
            <select aria-label=label on:change=move |event| draft.change(event_target_value(&event))>
                {options.iter().map(|&option| view! {
                    <option value=option selected=move || draft.get() == option>{option}</option>
                }).collect_view()}
            </select>
        </div>
    }
}

/// A stored secret is shown as a mask. The first edit replaces all of it: a character
/// typed beside the mask would otherwise be saved as "***x".
#[component]
pub fn SecretInput(
    label: &'static str,
    draft: Draft<String>,
    #[prop(optional)] class: &'static str,
    #[prop(optional)] placeholder: &'static str,
) -> impl IntoView {
    let clear_mask = move |event: web_sys::InputEvent| {
        if draft.get_untracked() == STORED_SECRET_MASK {
            // Before the edit happens, so the browser applies it to an empty field.
            event_target::<web_sys::HtmlInputElement>(&event).set_value("");
            draft.change(String::new());
        }
    };
    view! {
        <input
            type="password"
            class=class
            aria-label=label
            placeholder=placeholder
            prop:value=move || draft.get()
            on:beforeinput=clear_mask
            on:input=move |event| draft.change(event_target_value(&event))
        />
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn days_become_whole_seconds() {
        assert_eq!(whole_seconds(1.1), Some(95_040.0));
        assert_eq!(whole_seconds(0.5), Some(43_200.0));
        assert_eq!(whole_seconds(1e308), None);
    }

    #[test]
    fn a_blank_or_partial_number_is_a_problem_and_not_a_default() {
        Owner::new().with(|| {
            let draft = NumberDraft::starting_with("Highpass (Hz)", NumberRules::required().at_least(0.0), "50");
            let field = FieldDraft::Number(draft);
            assert!(!field.is_changed_untracked());
            draft.text().change("-".to_string());
            assert!(field.is_changed_untracked());
            assert_eq!(field.value_to_send().unwrap_err(), "Highpass (Hz): is not a number");
            draft.text().change("0".to_string());
            assert_eq!(field.value_to_send().unwrap(), serde_json::json!(0));
        });
    }
}
