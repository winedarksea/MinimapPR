//! What people started on alerts from this page. Kept for the whole page and not in the
//! card: a card is rebuilt when its list changes, and a camera may still be turning then.

use super::action_text::{offer_name, CAMERA_DESTINATION};
use crate::api::{get_alert_actions, patch_alert_status, run_alert_action, stop_ptz_node};
use crate::api::{ActionAnswer, ActionOffer, AlertActions, RequestProblem};
use crate::state::{Alert, AppState};
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;
use std::collections::HashMap;

/// A Stop can reach the server before the action it is meant for, so it is repeated until that one ends.
const STOP_REPEAT_MS: u32 = 1_000;
/// When Stop goes, the list moves up under the pointer. A press meant for Stop must not start an action.
const SETTLING_MS: u32 = 1_500;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatusChange {
    Acknowledge,
    Dismiss,
}

impl StatusChange {
    fn next_status(self) -> &'static str {
        match self {
            Self::Acknowledge => "acknowledged",
            Self::Dismiss => "dismissed",
        }
    }

    fn note(self) -> Option<&'static str> {
        (self == Self::Dismiss).then_some("dismissed from COP triage")
    }

    fn problem_text(self, problem: RequestProblem) -> String {
        let status = self.next_status();
        match problem {
            RequestProblem::Refused(reason) => format!("Not {status}: {reason}"),
            RequestProblem::NoAnswer(reason) => {
                format!("Perhaps not {status}: {reason}. The next refresh shows what the server has.")
            }
        }
    }
}

/// The request as it was shown when it was pressed.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct RequestedAction {
    number: u32,
    pub name: String,
    pub requested_ms: f64,
    pub is_camera: bool,
    /// The camera that Stop is for.
    pub stoppable: Option<StoppableCamera>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StoppableCamera {
    pub id: String,
    pub name: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct AlertWork {
    pub is_menu_open: bool,
    pub offered: Option<AlertActions>,
    pub is_loading: bool,
    pub load_problem: Option<String>,
    /// Counts loads, so that an earlier answer does not replace a later one.
    load_number: u32,
    pub running: Option<RequestedAction>,
    /// For a moment after a request ended nothing can be started.
    pub is_settling: bool,
    pub outcome: Option<(RequestedAction, ActionAnswer)>,
    pub stop_problem: Option<String>,
    pub is_status_change_pending: bool,
    pub status_change_problem: Option<String>,
}

#[derive(Clone, Copy)]
pub struct AlertWorkBoard {
    by_alert_id: RwSignal<HashMap<String, AlertWork>>,
    request_count: StoredValue<u32>,
}

/// Call once in the app; views get it with `use_alert_work`.
pub fn provide_alert_work() {
    provide_context(AlertWorkBoard { by_alert_id: RwSignal::new(HashMap::new()), request_count: StoredValue::new(0) });
}

pub fn use_alert_work() -> AlertWorkBoard {
    use_context::<AlertWorkBoard>().expect("AlertWorkBoard")
}

impl AlertWorkBoard {
    pub(super) fn part<T>(self, alert_id: &str, read: fn(&AlertWork) -> T) -> Memo<T>
    where
        T: Clone + PartialEq + Send + Sync + 'static,
    {
        let alert_id = alert_id.to_string();
        Memo::new(move |_| {
            self.by_alert_id.with(|works| works.get(&alert_id).map(read).unwrap_or_else(|| read(&AlertWork::default())))
        })
    }

    pub fn is_status_change_pending(self, alert_id: &str) -> Memo<bool> {
        self.part(alert_id, |work| work.is_status_change_pending)
    }

    pub fn status_change_problem(self, alert_id: &str) -> Memo<Option<String>> {
        self.part(alert_id, |work| work.status_change_problem.clone())
    }

    fn change<T>(self, alert_id: &str, change: impl FnOnce(&mut AlertWork) -> T) -> T {
        self.by_alert_id
            .try_update(|works| change(works.entry(alert_id.to_string()).or_default()))
            .expect("the board lives as long as the page")
    }

    pub(super) fn set_menu_open(self, alert_id: &str, is_open: bool) {
        self.change(alert_id, |work| {
            work.is_menu_open = is_open;
            // What was possible a while ago may not be now.
            work.offered = None;
        });
        if is_open {
            self.load(alert_id);
        }
    }

    /// A list that is already shown stays until the answer is there.
    pub(super) fn load(self, alert_id: &str) {
        let load_number = self.change(alert_id, |work| {
            work.is_loading = true;
            work.load_problem = None;
            work.load_number = work.load_number.wrapping_add(1);
            work.load_number
        });
        let alert_id = alert_id.to_string();
        spawn_local(async move {
            let answer = get_alert_actions(&alert_id).await;
            self.change(&alert_id, |work| {
                if work.load_number != load_number {
                    return;
                }
                work.is_loading = false;
                match answer {
                    Ok(actions) => work.offered = Some(actions),
                    Err(problem) => work.load_problem = Some(problem),
                }
            });
        });
    }

    /// Sends one request. Nothing happens while another one for this alert runs or has just ended.
    pub(super) fn run(self, alert_id: &str, offer: &ActionOffer) {
        let is_camera = offer.destination == CAMERA_DESTINATION;
        let target_name = offer.target_name.clone().or_else(|| offer.target_id.clone());
        let stoppable = offer
            .target_id
            .clone()
            .zip(target_name)
            .filter(|_| is_camera)
            .map(|(id, name)| StoppableCamera { id, name });
        self.request_count.update_value(|count| *count = count.wrapping_add(1));
        let request = RequestedAction {
            number: self.request_count.get_value(),
            name: offer_name(offer),
            requested_ms: js_sys::Date::now(),
            is_camera,
            stoppable,
        };
        let has_started = self.change(alert_id, |work| {
            if work.running.is_some() || work.is_settling || !offer.available {
                return false;
            }
            work.running = Some(request.clone());
            work.outcome = None;
            work.stop_problem = None;
            true
        });
        if !has_started {
            return;
        }
        let (alert_id, action, target_id) = (alert_id.to_string(), offer.action.clone(), offer.target_id.clone());
        spawn_local(async move {
            let answer = run_alert_action(&alert_id, &action, target_id.as_deref()).await;
            let is_menu_open = self.change(&alert_id, |work| {
                work.running = None;
                work.is_settling = true;
                work.outcome = Some((request, answer));
                work.is_menu_open
            });
            if is_menu_open {
                self.load(&alert_id);
            }
            TimeoutFuture::new(SETTLING_MS).await;
            self.change(&alert_id, |work| work.is_settling = false);
        });
    }

    /// Stops the camera now, and again until the running request of this page has ended.
    pub(super) fn stop_camera(self, alert_id: &str, camera_id: &str) {
        let running_number = move |alert_id: &str| {
            self.by_alert_id.with_untracked(|works| {
                works.get(alert_id).and_then(|work| work.running.as_ref()).map(|request| request.number)
            })
        };
        let (alert_id, camera_id) = (alert_id.to_string(), camera_id.to_string());
        let stopped_request = running_number(&alert_id);
        spawn_local(async move {
            loop {
                let problem = stop_ptz_node(&camera_id, None).await.err();
                self.change(&alert_id, |work| {
                    work.stop_problem = problem.map(|reason| format!("Stop failed: {reason}"));
                });
                if stopped_request.is_none() {
                    // It was asked for elsewhere; only the server knows how it went on.
                    self.load(&alert_id);
                    return;
                }
                TimeoutFuture::new(STOP_REPEAT_MS).await;
                if running_number(&alert_id) != stopped_request {
                    return;
                }
            }
        });
    }

    /// The alert changes only after the server said yes.
    pub fn change_status(self, state: &AppState, alert_id: &str, change: StatusChange) {
        let may_start = self.change(alert_id, |work| {
            if work.is_status_change_pending {
                return false;
            }
            work.is_status_change_pending = true;
            work.status_change_problem = None;
            true
        });
        if !may_start {
            return;
        }
        let (alerts, alert_id) = (state.alerts, alert_id.to_string());
        spawn_local(async move {
            let answer = patch_alert_status(&alert_id, change.next_status(), change.note()).await;
            if answer.is_ok() {
                alerts.update(|alerts| {
                    let shown: Option<&mut Alert> = alerts.iter_mut().find(|alert| alert.alert_id == alert_id);
                    if let Some(alert) = shown {
                        alert.status = Some(change.next_status().to_string());
                    }
                });
            }
            self.change(&alert_id, |work| {
                work.is_status_change_pending = false;
                work.status_change_problem = answer.err().map(|problem| change.problem_text(problem));
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_without_an_answer_is_not_called_refused() {
        let text = |problem| StatusChange::Acknowledge.problem_text(problem);
        assert_eq!(text(RequestProblem::Refused("HTTP 503".into())), "Not acknowledged: HTTP 503");
        assert!(text(RequestProblem::NoAnswer("no answer within 10 s".into())).starts_with("Perhaps not acknowledged"));
    }
}
