//! What people started on alerts from this page. Kept for the whole page and not in the
//! card: a card is rebuilt when its list changes, and a camera may still be turning then.

use super::action_text::{
    answer_text, offer_movement_text, offer_name, record_action_words, record_target_name, OutcomeTone, CAMERA_DESTINATION,
};
use super::lost_answers::{ending_by_camera_status, look_up_in_history, FollowBefore, KnownBefore, LostRequest};
use crate::api::{get_alert_actions, is_camera_state_unknown_after, patch_alert_status, run_alert_action};
use crate::api::{ActionAnswer, ActionOffer, ActionRecord, AlertActions, RequestProblem};
use crate::camera_movements::{use_camera_movements, CameraMovement, CameraMovements, MovementPhase};
use crate::state::alert_feed::is_open_alert;
use crate::state::feed_health::next_event_order;
use crate::state::{Alert, AppState, NodeStatus, PtzStatusData};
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
    pub fn next_status(self) -> &'static str {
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
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct RequestedAction {
    pub number: u32,
    pub action: String,
    pub name: String,
    pub requested_ms: f64,
    pub is_camera: bool,
    pub camera_id: Option<String>,
    pub known_before: KnownBefore,
}

impl RequestedAction {
    /// Its key in the camera strip, until its row is known.
    fn movement_key(&self) -> String {
        format!("request-{}", self.number)
    }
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

    /// Also when another browser asked. False while the history cannot be loaded: then only the
    /// server knows, and it refuses a second start.
    pub fn runs_already(&self, offer: &ActionOffer) -> bool {
        self.load_problem.is_none()
            && self.offered.as_ref().is_some_and(|offered| {
                offered.history.iter().any(|row| row.running && row.action == offer.action && row.target_id == offer.target_id)
            })
    }

    fn answered_row_ids(&self) -> Vec<String> {
        self.outcomes
            .iter()
            .filter_map(|(_, answer)| match answer {
                ActionAnswer::Recorded(record) => Some(record.id.clone()),
                _ => None,
            })
            .collect()
    }

    fn known_row_ids(&self) -> Vec<String> {
        let history = self.offered.iter().flat_map(|offered| offered.history.iter().map(|row| row.id.clone()));
        history.chain(self.answered_row_ids()).collect()
    }
}

#[derive(Clone, Copy)]
pub struct AlertWorkBoard {
    by_alert_id: RwSignal<HashMap<String, AlertWork>>,
    request_count: StoredValue<u32>,
    cameras: CameraMovements,
    ptz_nodes: Memo<Vec<NodeStatus>>,
}

fn is_unknown(request: &RequestedAction, answer: &ActionAnswer) -> bool {
    answer_text(answer, request.is_camera).tone == OutcomeTone::Unknown
}

/// Nothing says yet how it ended.
fn is_open(request: &RequestedAction, answer: &ActionAnswer) -> bool {
    matches!(answer_text(answer, request.is_camera).tone, OutcomeTone::Unknown | OutcomeTone::Running)
}

/// Then its card says why it failed, and the strip keeps the camera until a Stop is confirmed.
fn may_still_turn(record: &ActionRecord) -> bool {
    let has_aimed = record.detail.as_deref() == Some("aimed_without_still");
    !has_aimed && is_camera_state_unknown_after(&record.status, record.failure_class.as_deref())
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

fn movement_of_row(record: &ActionRecord, offers: &[ActionOffer]) -> Option<CameraMovement> {
    Some(CameraMovement {
        key: row_key(&record.id),
        camera_id: record.target_id.clone()?,
        camera_name: record_target_name(record, offers)?,
        text: record_action_words(record),
        phase: MovementPhase::Running,
    })
}

/// Call once in the app, after `AppState` and `provide_camera_movements`; views get it with `use_alert_work`.
pub fn provide_alert_work() {
    provide_context(AlertWorkBoard {
        by_alert_id: RwSignal::new(HashMap::new()),
        request_count: StoredValue::new(0),
        cameras: use_camera_movements(),
        ptz_nodes: use_context::<AppState>().expect("AppState").ptz_nodes,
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
            self.remember_cameras(answer.as_ref().ok());
            self.look_up_lost_answers(&alert_id, answer.as_ref().ok());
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
                !work.moved_elsewhere.is_empty() || self.awaits_lost_answer(work)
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

    fn remember_cameras(self, actions: Option<&AlertActions>) {
        for offer in actions.iter().flat_map(|actions| &actions.actions) {
            if let Some(camera_id) = offer.target_id.as_ref().filter(|_| offer.destination == CAMERA_DESTINATION) {
                self.cameras.remember_camera(camera_id, offer.target_name.as_ref().unwrap_or(camera_id));
            }
        }
    }

    fn camera_status(self, camera_id: Option<&String>) -> Option<PtzStatusData> {
        self.ptz_nodes.with_untracked(|nodes| nodes.iter().find(|node| Some(&node.node_id) == camera_id)?.ptz_status.clone())
    }

    /// Only while the strip shows it: a confirmed Stop settles it for the camera as well.
    fn awaits_lost_answer(self, work: &AlertWork) -> bool {
        work.outcomes.iter().any(|(request, answer)| {
            matches!(answer, ActionAnswer::Unknown(_)) && self.cameras.is_shown(&request.movement_key())
        })
    }

    /// `actions`: none when the history could not be loaded.
    fn look_up_lost_answers(self, alert_id: &str, actions: Option<&AlertActions>) {
        let found = self.change(alert_id, |work| {
            let mut taken_row_ids = work.answered_row_ids();
            let mut found = Vec::new();
            for (request, answer) in work.outcomes.iter_mut().filter(|(_, answer)| matches!(answer, ActionAnswer::Unknown(_))) {
                let by_history = actions.map_or(LostRequest::StillUnknown, |actions| {
                    look_up_in_history(request, &actions.history, &taken_row_ids)
                });
                let result = match by_history {
                    LostRequest::StillUnknown => {
                        let follow = self.camera_status(request.camera_id.as_ref()).and_then(|status| status.follow);
                        ending_by_camera_status(request, alert_id, follow.as_ref())
                            .map_or(LostRequest::StillUnknown, LostRequest::Found)
                    }
                    known => known,
                };
                if let LostRequest::Found(record) = &result {
                    taken_row_ids.push(record.id.clone());
                    *answer = ActionAnswer::Recorded(record.clone());
                }
                found.push((request.clone(), answer.clone(), result));
            }
            found
        });
        let offers = actions.map(|actions| actions.actions.as_slice()).unwrap_or_default();
        for (request, answer, result) in found {
            let key = request.movement_key();
            match result {
                LostRequest::StillUnknown => {}
                LostRequest::Found(record) if record.running => {
                    if let Some(movement) = movement_of_row(&record, offers).filter(|_| self.cameras.is_shown(&key)) {
                        self.cameras.take_over(&key, movement);
                    }
                }
                // The server ended before it stored how it went.
                LostRequest::Found(record) if is_unknown(&request, &answer) || may_still_turn(&record) => {}
                LostRequest::Found(_) | LostRequest::EndedSomehow => self.cameras.end(&key),
            }
        }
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
            .filter_map(|record| movement_of_row(record, &actions.actions))
            .collect();
        for ended in known.iter().filter(|movement| !running.iter().any(|other| other.key == movement.key)) {
            let row = actions.history.iter().find(|record| row_key(&record.id) == ended.key);
            if row.is_some_and(may_still_turn) && self.cameras.is_shown(&ended.key) {
                self.cameras.show(CameraMovement { phase: MovementPhase::Unknown, ..ended.clone() });
            } else {
                self.cameras.end(&ended.key);
            }
        }
        for movement in &running {
            self.cameras.show(movement.clone());
        }
        self.change(alert_id, |work| work.moved_elsewhere = running);
    }

    /// Sends one request. Nothing happens while another one for this alert runs or has just
    /// ended, while the same action still goes on for this camera, or while the camera is being stopped.
    pub(super) fn run(self, alert_id: &str, offer: &ActionOffer) {
        let is_camera = offer.destination == CAMERA_DESTINATION;
        let camera_id = offer.target_id.clone().filter(|_| is_camera);
        if camera_id.as_ref().is_some_and(|camera_id| self.cameras.is_stopping_untracked(camera_id)) {
            return;
        }
        self.request_count.update_value(|count| *count = count.wrapping_add(1));
        let known_before = KnownBefore {
            row_ids: self.change(alert_id, |work| work.known_row_ids()),
            follow: match self.camera_status(camera_id.as_ref()) {
                None => FollowBefore::NotKnown,
                Some(status) => status.follow.map_or(FollowBefore::None, |follow| FollowBefore::StartedAt(follow.started_ns)),
            },
        };
        let request = RequestedAction {
            number: self.request_count.get_value(),
            action: offer.action.clone(),
            name: offer_name(offer),
            requested_ms: js_sys::Date::now(),
            is_camera,
            camera_id,
            known_before,
        };
        let has_started = self.change(alert_id, |work| {
            if work.running.is_some() || work.is_settling || work.runs_already(offer) || !offer.available {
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
            key: request.movement_key(),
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
                } else if is_unknown(&request, &answer) || matches!(&answer, ActionAnswer::Recorded(record) if may_still_turn(record)) {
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
                work.is_menu_open || !work.moved_elsewhere.is_empty() || self.awaits_lost_answer(work)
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
        let is_open = alerts.with_untracked(|alerts| {
            alerts.iter().any(|alert| alert.alert_id == alert_id && is_open_alert(alert))
        });
        status_changes.update(|changes| changes.sent(&alert_id, is_open));
        spawn_local(async move {
            let answer = patch_alert_status(&alert_id, change.next_status(), change.note()).await;
            if answer.is_ok() {
                status_changes.update(|changes| changes.confirmed(&alert_id, next_event_order()));
                alerts.update(|alerts| {
                    let shown: Option<&mut Alert> = alerts.iter_mut().find(|alert| alert.alert_id == alert_id);
                    if let Some(alert) = shown {
                        alert.status = Some(change.next_status().to_string());
                    }
                });
            } else {
                status_changes.update(|changes| changes.not_confirmed(&alert_id));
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
