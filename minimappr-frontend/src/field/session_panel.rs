//! The group session: host, join, what went wrong and a way out of it.

use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;

use super::field_configuration::JOIN_CODE_INPUT_MAXIMUM_LENGTH;
use super::field_signals::FieldSignals;
use super::join_code_state::JoinCodeState;
use super::relay_session_controller::{host_new_session, join_session_by_code, renew_join_code, leave_session};
use super::session_notice::session_notice_texts;
use super::session_phase::{SessionPhase, SessionRole};
use crate::state::AppState;

#[component]
pub fn ConnectionBadge() -> impl IntoView {
    let signals = expect_context::<FieldSignals>();
    view! { <span class="field-badge" data-testid="connection-badge">{move || signals.session_phase.get().badge_text()}</span> }
}

#[component]
pub fn SessionNotice() -> impl IntoView {
    let signals = expect_context::<FieldSignals>();
    // A memo, so that an unrelated change does not announce it again.
    let texts = Memo::new(move |_| {
        signals.join_code.with(|code| session_notice_texts(signals.session_phase.get(), code, signals.unsent_sounds.get()))
    });
    move || {
        let texts = texts.get();
        (!texts.is_empty()).then(|| {
            view! {
                <section class="field-problem" role="status" data-testid="session-notice">
                    {texts.into_iter().map(|text| view! { <p>{text}</p> }).collect_view()}
                </section>
            }
        })
    }
}

#[component]
pub fn SessionPanel() -> impl IntoView {
    let signals = expect_context::<FieldSignals>();
    let app_state = StoredValue::new(expect_context::<AppState>());
    let typed_code = RwSignal::new(String::new());
    let enter = move |role: SessionRole| match role {
        SessionRole::Host => spawn_local(host_new_session(signals, app_state.get_value())),
        SessionRole::Joiner => spawn_local(join_session_by_code(typed_code.get_untracked(), signals, app_state.get_value())),
    };
    let leave = move |_| leave_session(signals, &app_state.get_value());
    let entry_closed = move || !signals.session_phase.get().may_enter();
    let failure = move || {
        signals.session_phase.get().failure().map(|(role, failure)| {
            let what = if role == SessionRole::Host { "The session did not start. " } else { "Join failed. " };
            view! {
                <div class="field-problem" role="alert" data-testid="session-failure">
                    <p>{what} {failure.text()}</p>
                    <div class="field-row">
                        <button data-testid="retry-session" on:click=move |_| enter(role)>"Retry"</button>
                        <button data-testid="leave-session" on:click=leave>"Leave"</button>
                    </div>
                </div>
            }
        })
    };
    let used_up_code = move || {
        let code = signals.join_code.get();
        let renewing = matches!(code, JoinCodeState::UsedUp { renewing: true, .. });
        code.used_up_text().map(|text| {
            view! {
                <div class="field-problem" role="alert" data-testid="join-code-used-up">
                    <p>{text}</p>
                    <button data-testid="new-join-code" prop:disabled=renewing on:click=move |_| spawn_local(renew_join_code(signals))>
                        "Make a new code"
                    </button>
                </div>
            }
        })
    };
    let leave_running_session = move || {
        let label = match signals.session_phase.get() {
            SessionPhase::Entering { .. } => "Cancel",
            SessionPhase::InSession { .. } => "Leave",
            SessionPhase::Solo | SessionPhase::Failed { .. } => return None,
        };
        Some(view! { <button data-testid="leave-session" on:click=leave>{label}</button> })
    };
    view! {
        <section class="field-card">
            <h2>"Group"</h2>
            <p data-testid="group-coverage">
                {move || signals.group_members.with(|members| members.coverage_text(signals.session_phase.get()))}
            </p>
            {failure}
            <div class="field-row">
                <button data-testid="host-session" prop:disabled=entry_closed on:click=move |_| enter(SessionRole::Host)>"Host session"</button>
                <input
                    data-testid="join-code-input"
                    aria-label="Join code"
                    placeholder="Code, like K7QX-731904"
                    autocomplete="off"
                    autocapitalize="characters"
                    maxlength=JOIN_CODE_INPUT_MAXIMUM_LENGTH
                    prop:value=move || typed_code.get()
                    on:input=move |event| typed_code.set(event_target_value(&event))
                />
                <button data-testid="join-session" prop:disabled=entry_closed on:click=move |_| enter(SessionRole::Joiner)>"Join"</button>
            </div>
            <p prop:hidden=move || signals.join_code.with(|code| code.usable_code().is_none())>"Join code: " <strong data-testid="join-code">{move || signals.join_code.with(|code| code.usable_code().unwrap_or_default().to_string())}</strong></p>
            {used_up_code}
            <p data-testid="relay-role">{move || signals.session_phase.get().role_text()}</p>
            <p data-testid="session-progress" aria-live="polite">{move || signals.session_phase.get().progress_text()}</p>
            <div class="field-row">{leave_running_session}</div>
        </section>
    }
}
