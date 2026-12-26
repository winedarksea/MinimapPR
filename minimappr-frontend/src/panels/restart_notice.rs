//! "Restart required": which saved settings the running server has not picked up yet.
//!
//! Only the answer to a save names them, so the browser remembers them until the
//! server has another start time, or a later save of the same setting no longer lists it.

use crate::prefs;
use gloo_net::http::Request;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::time::Duration;

const STORAGE_KEY: &str = "mmp.pending_restart.v1";
const RESTART_CHECK_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
struct PendingRestart {
    #[serde(default)]
    setting_keys: BTreeSet<String>,
    /// Start time of the server that asked for the restart, once known.
    #[serde(default)]
    server_started_ns: Option<i64>,
}

impl PendingRestart {
    fn server_seen(&mut self, started_ns: i64) {
        match self.server_started_ns {
            Some(known) if known != started_ns => *self = Self::default(),
            _ if self.setting_keys.is_empty() => {}
            _ => self.server_started_ns = Some(started_ns),
        }
    }

    fn settings_saved(&mut self, saved_keys: &[String], restart_required: &[String]) {
        for key in saved_keys {
            self.setting_keys.remove(key);
        }
        self.setting_keys.extend(restart_required.iter().cloned());
        if self.setting_keys.is_empty() {
            self.server_started_ns = None;
        }
    }
}

#[derive(Deserialize)]
struct ServerRunTime {
    now_ns: i64,
    uptime_ns: Option<i64>,
}

/// `None` when the server cannot be asked; the notice then stays as it is.
async fn server_started_ns() -> Option<i64> {
    let answer = Request::get("/api/v1/system/diagnostics").send().await.ok()?;
    if !answer.ok() {
        return None;
    }
    let run_time = answer.json::<ServerRunTime>().await.ok()?;
    Some(run_time.now_ns - run_time.uptime_ns?)
}

/// Provided by the settings layout for the forms on its pages.
#[derive(Clone, Copy)]
pub struct RestartNotice(RwSignal<PendingRestart>);

impl RestartNotice {
    pub fn load() -> Self {
        Self(RwSignal::new(prefs::get_json(STORAGE_KEY).unwrap_or_default()))
    }

    fn change(self, change: impl FnOnce(&mut PendingRestart)) {
        // Through the storage, so that a save finishing after its page was left still counts.
        let mut pending: PendingRestart = prefs::get_json(STORAGE_KEY).unwrap_or_default();
        change(&mut pending);
        prefs::set_json(STORAGE_KEY, &pending);
        let _ = self.0.try_set(pending);
    }

    async fn check_for_restart(self) {
        if let Some(started_ns) = server_started_ns().await {
            self.change(|pending| pending.server_seen(started_ns));
        }
    }

    /// Call after each accepted save.
    pub async fn settings_saved(self, saved_keys: Vec<String>, restart_required: Vec<String>) {
        // First drop what an unnoticed restart has already applied; those keys are not this save's.
        if !restart_required.is_empty() {
            self.check_for_restart().await;
        }
        self.change(|pending| pending.settings_saved(&saved_keys, &restart_required));
        if !restart_required.is_empty() {
            self.check_for_restart().await;
        }
    }
}

#[component]
pub fn RestartNoticeBanner(notice: RestartNotice) -> impl IntoView {
    let is_pending = Memo::new(move |_| notice.0.with(|pending| !pending.setting_keys.is_empty()));
    Effect::new(move |_| {
        if !is_pending.get() {
            return;
        }
        spawn_local(notice.check_for_restart());
        let check = move || spawn_local(notice.check_for_restart());
        if let Ok(timer) = set_interval_with_handle(check, RESTART_CHECK_INTERVAL) {
            on_cleanup(move || timer.clear());
        }
    });
    view! {
        {move || is_pending.get().then(|| view! {
            <p class="restart-notice" role="status">
                {move || notice.0.with(|pending| {
                    let keys: Vec<&str> = pending.setting_keys.iter().map(String::as_str).collect();
                    format!("Restart required to apply: {}", keys.join(", "))
                })}
            </p>
        })}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(names: &[&str]) -> Vec<String> {
        names.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn it_stays_until_the_server_has_another_start_time() {
        let mut pending = PendingRestart::default();
        pending.settings_saved(&keys(&["trigger_rms", "yamnet"]), &keys(&["trigger_rms"]));
        pending.server_seen(100);
        pending.server_seen(100);
        assert_eq!(pending.setting_keys, BTreeSet::from(["trigger_rms".to_string()]));
        pending.settings_saved(&keys(&["other"]), &[]);
        assert!(!pending.setting_keys.is_empty(), "another save does not clear it");
        pending.server_seen(200);
        assert_eq!(pending, PendingRestart::default());
    }

    #[test]
    fn a_later_save_can_say_it_is_no_longer_needed() {
        let mut pending = PendingRestart::default();
        pending.settings_saved(&keys(&["a", "b"]), &keys(&["a", "b"]));
        pending.settings_saved(&keys(&["a"]), &[]);
        assert_eq!(pending.setting_keys, BTreeSet::from(["b".to_string()]));
        pending.settings_saved(&keys(&["b"]), &[]);
        assert_eq!(pending, PendingRestart::default());
    }
}
