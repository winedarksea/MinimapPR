//! What people started on alerts from this page. Kept for the whole page and not in the
//! card: a card is rebuilt when its list changes, and a camera may still be turning then.

use super::action_text::{
    answer_text, offer_movement_text, offer_name, record_action_words, record_target_name, OutcomeTone, CAMERA_DESTINATION,
};
use crate::api::{get_alert_actions, patch_alert_status, run_alert_action};
use crate::api::{ActionAnswer, ActionOffer, AlertActions, RequestProblem};
use crate::camera_movements::{use_camera_movements, CameraMovement, CameraMovements, MovementPhase};
use crate::state::alert_feed::is_open_alert;
use crate::state::feed_health::next_event_order;
use crate::state::{Alert, AppState};
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;
use std::collections::HashMap;

/// When a request ends, the list moves under the pointer. A late press must not start an action.
const SETTLING_MS: u32 = 1_500;
/// While a camera moves that this page did not ask for, nothing else tells when it ends.
const MOVED_ELSEWHERE_CHECK_MS: u32 = 3_000;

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
    action: String,
    pub name: String,
    pub requested_ms: f64,
    pub is_camera: bool,
    pub camera_id: Option<String>,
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
    /// The last one, after all earlier ones of which nobody knows how they went.
    pub outcomes: Vec<(RequestedAction, ActionAnswer)>,
    /// Shown in the camera strip, and asked about until they end. Also those of this page
    /// that go on after their answer.
    moved_elsewhere: Vec<CameraMovement>,
    pub is_status_change_pending: bool,
    pub status_change_problem: Option<String>,
}

impl AlertWork {
    /// The answer to a request that goes on says only that it began; its row says how it ended.
    fn update_running_outcomes(&mut self, actions: &AlertActions) {
        for (_, answer) in &mut self.outcomes {
            let ActionAnswer::Recorded(shown) = answer else { continue };
            if let Some(row) = actions.history.iter().find(|row| shown.running && row.id == shown.id) {
                *shown = row.clone();
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct AlertWorkBoard {
    by_alert_id: RwSignal<HashMap<String, AlertWork>>,
    request_count: StoredValue<u32>,
    cameras: CameraMovements,
}

fn is_unknown(request: &RequestedAction, answer: &ActionAnswer) -> bool {
    answer_text(answer, request.is_camera).tone == OutcomeTone::Unknown
}

/// Nothing says yet how it ended.
fn is_open(request: &RequestedAction, answer: &ActionAnswer) -> bool {
    matches!(answer_text(answer, request.is_camera).tone, OutcomeTone::Unknown | OutcomeTone::Running)
}

/// The row of an action that goes on after its answer, as Follow does.
fn running_row_key(answer: &ActionAnswer) -> Option<String> {
    match answer {
        ActionAnswer::Recorded(record) if record.running => Some(row_key(&record.id)),
        _ => None,
    }
}

fn row_key(record_id: &str) -> String {
    format!("row-{record_id}")
}

/// Call once in the app, after `provide_camera_movements`; views get it with `use_alert_work`.
pub fn provide_alert_work() {
    provide_context(AlertWorkBoard {
        by_alert_id: RwSignal::new(HashMap::new()),
        request_count: StoredValue::new(0),
        cameras: use_camera_movements(),
    });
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
        self.change(alert_id, |work| work.load_problem = None);
        self.load_quietly(alert_id);
    }

    fn load_quietly(self, alert_id: &str) {
        let load_number = self.change(alert_id, |work| {
            work.is_loading = true;
            work.load_number = work.load_number.wrapping_add(1);
            work.load_number
        });
        let alert_id = alert_id.to_string();
        spawn_local(async move {
            let answer = get_alert_actions(&alert_id).await;
            let is_newest = self.change(&alert_id, |work| work.load_number == load_number);
            if !is_newest {
                return;
            }
            self.follow_cameras_moved_elsewhere(&alert_id, answer.as_ref().ok());
            let is_watched = self.change(&alert_id, |work| {
                work.is_loading = false;
                match answer {
                    Ok(actions) => {
                        work.update_running_outcomes(&actions);
                        work.offered = Some(actions);
                        work.load_problem = None;
                    }
                    Err(problem) => work.load_problem = Some(problem),
                }
                !work.moved_elsewhere.is_empty()
            });
            if !is_watched {
                return;
            }
            TimeoutFuture::new(MOVED_ELSEWHERE_CHECK_MS).await;
            if self.change(&alert_id, |work| work.load_number == load_number) {
                self.load_quietly(&alert_id);
            }
        });
    }

    /// Shows the camera movements that another page asked for, or this one before it was
    /// reloaded, and ends those that the history has as finished. `actions`: none when the
    /// history could not be loaded.
    fn follow_cameras_moved_elsewhere(self, alert_id: &str, actions: Option<&AlertActions>) {
        let known = self.change(alert_id, |work| std::mem::take(&mut work.moved_elsewhere));
        let Some(actions) = actions else {
            let still_shown = known
                .into_iter()
                // One that a confirmed Stop ended is not asked for any more.
                .filter(|movement| self.cameras.is_shown(&movement.key))
                .map(|movement| CameraMovement { phase: MovementPhase::Unknown, ..movement })
                .inspect(|movement| self.cameras.show(movement.clone()))
                .collect();
            self.change(alert_id, |work| work.moved_elsewhere = still_shown);
            return;
        };
        // The request of this page is on the board already, and its row has no other mark.
        let own_request = self.change(alert_id, |work| {
            work.running.as_ref().map(|request| (request.action.clone(), request.camera_id.clone()))
        });
        let running: Vec<CameraMovement> = actions
            .history
            .iter()
            .filter(|record| record.running && record.destination == CAMERA_DESTINATION)
            .filter(|record| Some((record.action.clone(), record.target_id.clone())) != own_request)
            .filter_map(|record| {
                Some(CameraMovement {
                    key: row_key(&record.id),
                    camera_id: record.target_id.clone()?,
                    camera_name: record_target_name(record, &actions.actions)?,
                    text: record_action_words(record),
                    phase: MovementPhase::Running,
                })
            })
            .collect();
        for ended in known.iter().filter(|movement| !running.iter().any(|other| other.key == movement.key)) {
            self.cameras.end(&ended.key);
        }
        for movement in &running {
            self.cameras.show(movement.clone());
        }
        self.change(alert_id, |work| work.moved_elsewhere = running);
    }

    /// Sends one request. Nothing happens while another one for this alert runs or has just
    /// ended, or while the camera is being stopped.
    pub(super) fn run(self, alert_id: &str, offer: &ActionOffer) {
        let is_camera = offer.destination == CAMERA_DESTINATION;
        let camera_id = offer.target_id.clone().filter(|_| is_camera);
        if camera_id.as_ref().is_some_and(|camera_id| self.cameras.is_stopping_untracked(camera_id)) {
            return;
        }
        self.request_count.update_value(|count| *count = count.wrapping_add(1));
        let request = RequestedAction {
            number: self.request_count.get_value(),
            action: offer.action.clone(),
            name: offer_name(offer),
            requested_ms: js_sys::Date::now(),
            is_camera,
            camera_id,
        };
        let has_started = self.change(alert_id, |work| {
            if work.running.is_some() || work.is_settling || !offer.available {
                return false;
            }
            work.running = Some(request.clone());
            // One without a known end may still be going on.
            work.outcomes.retain(|(request, answer)| is_open(request, answer));
            true
        });
        if !has_started {
            return;
        }
        let movement = request.camera_id.clone().map(|camera_id| CameraMovement {
            key: format!("request-{}", request.number),
            camera_name: offer.target_name.clone().unwrap_or_else(|| camera_id.clone()),
            camera_id,
            text: offer_movement_text(offer),
            phase: MovementPhase::Running,
        });
        if let Some(movement) = &movement {
            self.cameras.show(movement.clone());
        }
        let (alert_id, action, target_id) = (alert_id.to_string(), offer.action.clone(), offer.target_id.clone());
        spawn_local(async move {
            let answer = run_alert_action(&alert_id, &action, target_id.as_deref()).await;
            // From here on the history tells when it ends.
            let going_on = movement
                .as_ref()
                .and_then(|movement| Some(CameraMovement { key: running_row_key(&answer)?, ..movement.clone() }));
            if let Some(movement) = movement {
                if let Some(going_on) = &going_on {
                    self.cameras.take_over(&movement.key, going_on.clone());
                } else if is_unknown(&request, &answer) {
                    self.cameras.show(CameraMovement { phase: MovementPhase::Unknown, ..movement });
                } else {
                    self.cameras.end(&movement.key);
                }
            }
            let must_load = self.change(&alert_id, |work| {
                work.running = None;
                work.is_settling = true;
                work.outcomes.push((request, answer));
                work.moved_elsewhere.extend(going_on);
                work.is_menu_open || !work.moved_elsewhere.is_empty()
            });
            if must_load {
                self.load(&alert_id);
            }
            TimeoutFuture::new(SETTLING_MS).await;
            self.change(&alert_id, |work| work.is_settling = false);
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
        let (alerts, status_changes, alert_id) = (state.alerts, state.alert_status_changes, alert_id.to_string());
        spawn_local(async move {
            let answer = patch_alert_status(&alert_id, change.next_status(), change.note()).await;
            if answer.is_ok() {
                let was_open = alerts.with_untracked(|alerts| {
                    alerts.iter().any(|alert| alert.alert_id == alert_id && is_open_alert(alert))
                });
                status_changes.update(|changes| changes.record(&alert_id, was_open, next_event_order()));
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
