//! Sends Stop, and keeps sending it.

use super::board::{CameraLine, CameraMovement, MovementBoard, StopState};
use super::known_cameras::{with_known_cameras, KnownCameras};
use crate::api::{hold_back_other_requests, page_id, stop_ptz_node, StopOutcome, StopReason};
use futures::future::{select, select_all, AbortHandle, Abortable, Either, LocalBoxFuture};
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;
use std::collections::HashMap;

/// A Stop can reach the server before the movement it is meant for, or get lost.
const STOP_REPEAT_MS: u32 = 1_000;
/// The rule for a Stop without an answer: the next one follows after 1.8 s, then every 4 s in case
/// none has reached the server, while the oldest is listened to for 8 s, because the server says
/// after 7.5 s at the latest whether the camera has stopped.
const FIRST_REPEAT_UNANSWERED_MS: u32 = 1_800;
const NEXT_REPEAT_UNANSWERED_MS: u32 = 4_000;
const STOP_ANSWER_LIMIT_MS: u32 = 8_000;
/// To one camera. A browser has few connections, and one that hangs keeps its own.
const MAX_OPEN_STOPS: usize = 2;
/// With `STOP_REPEAT_MS`, longer than an action can take (`ACTION_TIMEOUT_MS` in `api/alert_actions.rs`).
pub(super) const MAX_STOP_ATTEMPTS: u32 = 180;
/// Between the answer to a Stop and the next Stop, for the server to accept a held move.
const TIME_FOR_WAITING_MOVE_MS: u32 = 600;
/// A line does not vanish at once, or a further press on Stop would hit what lies below it.
const LINGER_MS: u32 = 1_500;
/// Long enough to read how a Stop ended where nothing else shows it.
const OUTCOME_SHOWN_MS: u32 = 5_000;

/// A Stop whose answer is still waited for. Dropping it gives it up; if the server has it, it stops
/// the camera all the same.
struct OpenStop {
    sent_ms: f64,
    answer: LocalBoxFuture<'static, Result<StopOutcome, String>>,
}

/// None: there was no answer until then.
async fn next_answer_until(due_ms: f64, open_stops: &mut Vec<OpenStop>) -> Option<Result<StopOutcome, String>> {
    let is_due = TimeoutFuture::new((due_ms - monotonic_ms()).max(0.0) as u32);
    if open_stops.is_empty() {
        is_due.await;
        return None;
    }
    let (answer, answered) = match select(select_all(open_stops.iter_mut().map(|stop| &mut stop.answer)), is_due).await {
        Either::Left(((answer, answered, _), _)) => (answer, answered),
        Either::Right(_) => return None,
    };
    open_stops.remove(answered);
    Some(answer)
}

/// The Stop requests to one camera.
#[derive(Default)]
pub(super) struct StopRequests {
    pub sent_count: u32,
    /// At least one has no answer yet.
    pub is_open: bool,
    /// A held move wants to be sent as soon as none is open.
    pub is_move_waiting: bool,
    repeats: Option<AbortHandle>,
    /// Of the Stop that is repeated.
    pub press_id: Option<String>,
}

impl StopRequests {
    fn begin(&mut self) {
        self.sent_count = self.sent_count.wrapping_add(1);
        self.is_open = true;
    }

    pub fn end_repeats(&mut self) {
        if let Some(repeats) = self.repeats.take() {
            repeats.abort();
        }
        self.is_open = false;
    }
}

#[derive(Clone, Copy)]
pub struct CameraMovements {
    pub(super) board: RwSignal<MovementBoard>,
    press_count: StoredValue<u32>,
    requests: StoredValue<HashMap<String, StopRequests>>,
    pub(super) known_cameras: KnownCameras,
}

/// Call once in the app; views get it with `use_camera_movements`.
pub fn provide_camera_movements() {
    provide_context(CameraMovements {
        board: RwSignal::new(MovementBoard::default()),
        press_count: StoredValue::new(0),
        requests: StoredValue::new(HashMap::new()),
        known_cameras: KnownCameras::load(),
    });
}

pub fn use_camera_movements() -> CameraMovements {
    use_context::<CameraMovements>().expect("CameraMovements")
}

impl CameraMovements {
    pub(super) fn change<T>(self, change: impl FnOnce(&mut MovementBoard) -> T) -> T {
        self.board.try_update(change).expect("the board lives as long as the page")
    }

    /// While `is_state_unknown` also the cameras of which nothing is known but the name.
    pub(super) fn lines(self, is_state_unknown: Memo<bool>) -> Memo<Vec<CameraLine>> {
        Memo::new(move |_| {
            let lines = self.board.with(MovementBoard::lines);
            if !is_state_unknown.get() {
                return lines;
            }
            let mut lines = with_known_cameras(lines, self.known_cameras.names());
            for line in lines.iter_mut().filter(|line| line.stop.is_none()) {
                line.stop = self.board.with(|board| board.stop_state_or_last_confirmed(&line.camera_id));
            }
            lines
        })
    }

    /// For its Stop while the list of devices is missing.
    pub fn remember_camera(self, camera_id: &str, camera_name: &str) {
        self.known_cameras.remember(camera_id, camera_name);
    }

    pub fn show(self, movement: CameraMovement) {
        self.change(|board| board.show(movement));
    }

    /// Goes on as `movement`, without a moment in which it is not shown.
    pub fn take_over(self, key: &str, movement: CameraMovement) {
        self.change(|board| board.take_over(key, movement));
    }

    /// Known to have ended. Nothing happens for a key that is not shown.
    pub fn end(self, key: &str) {
        if !self.is_shown(key) {
            return;
        }
        self.change(|board| board.end(key));
        let key = key.to_string();
        spawn_local(async move {
            TimeoutFuture::new(LINGER_MS).await;
            self.change(|board| board.drop_ended(&key));
        });
    }

    pub fn is_shown(self, key: &str) -> bool {
        self.board.with_untracked(|board| board.is_open(key))
    }

    /// Reactive. While true, nothing new should be asked of the camera.
    pub fn is_stopping(self, camera_id: &str) -> bool {
        self.board.with(|board| board.is_stopping(camera_id))
    }

    pub fn is_stopping_untracked(self, camera_id: &str) -> bool {
        self.board.with_untracked(|board| board.is_stopping(camera_id))
    }

    pub fn stop_state(self, camera_id: &str) -> Memo<Option<StopState>> {
        let camera_id = camera_id.to_string();
        Memo::new(move |_| self.board.with(|board| board.stop_state(&camera_id)))
    }

    /// Stops the camera now, then again each second; see the module. A further press starts anew.
    pub fn stop(self, camera_id: &str, camera_name: &str) {
        let number = self.next_press_number();
        let press_id = Some(format!("{}-{number}", page_id()));
        self.press_stop(number, camera_id, camera_name, StopReason { press_id, ..Default::default() });
    }

    /// One of all cameras. Without a press id each repeat stops the camera, whoever moves it by then.
    pub fn stop_with_all(self, camera_id: &str, camera_name: &str) {
        self.press_stop(self.next_press_number(), camera_id, camera_name, StopReason::default());
    }

    fn press_stop(self, number: u32, camera_id: &str, camera_name: &str, reason: StopReason) {
        self.change(|board| board.press_stop(number, camera_id, camera_name));
        self.repeat_stop(camera_id, number, reason, MAX_STOP_ATTEMPTS);
    }

    pub(super) fn next_press_number(self) -> u32 {
        self.press_count.update_value(|count| *count = count.wrapping_add(1));
        self.press_count.get_value()
    }

    /// For a press that is on the board. Ends the repeats of the press before it.
    pub(super) fn repeat_stop(self, camera_id: &str, number: u32, reason: StopReason, max_attempts: u32) {
        let (repeats, registration) = AbortHandle::new_pair();
        self.with_requests(camera_id, |requests| {
            if let Some(repeats_before) = requests.repeats.replace(repeats) {
                repeats_before.abort();
            }
            requests.press_id = reason.press_id.clone();
            requests.begin();
        });
        // Before the request: it frees the connection that the request needs.
        hold_back_other_requests(true);

        let camera_id = camera_id.to_string();
        spawn_local(async move {
            let repeats = self.send_until_stopped(camera_id, number, reason, max_attempts);
            // Err: a further press, or a held move, took its place.
            let _ = Abortable::new(repeats, registration).await;
        });
    }

    /// Sends Stop again until it is confirmed and nothing is left to stop, or a newer move began;
    /// see the rule above.
    async fn send_until_stopped(self, camera_id: String, number: u32, reason: StopReason, max_attempts: u32) {
        let needs_another = || self.board.with_untracked(|board| board.needs_another_stop(&camera_id, number));
        let mut open_stops: Vec<OpenStop> = Vec::new();
        'sending: for attempt in 1..=max_attempts {
            if attempt > 1 {
                self.with_requests(&camera_id, StopRequests::begin);
            }
            // The oldest is the nearest to its answer.
            open_stops.truncate(MAX_OPEN_STOPS - 1);
            let sent_ms = monotonic_ms();
            let (id, reason) = (camera_id.clone(), reason.clone());
            let answer = async move { stop_ptz_node(&id, &reason, STOP_ANSWER_LIMIT_MS).await };
            open_stops.push(OpenStop { sent_ms, answer: Box::pin(answer) });
            let unanswered_ms = if attempt == 1 { FIRST_REPEAT_UNANSWERED_MS } else { NEXT_REPEAT_UNANSWERED_MS };
            let mut due_ms = sent_ms + f64::from(unanswered_ms);

            while let Some(answer) = next_answer_until(due_ms, &mut open_stops).await {
                if answer.is_ok() {
                    open_stops.clear();
                }
                let is_move_waiting = self.with_requests(&camera_id, |requests| {
                    requests.is_open = !open_stops.is_empty();
                    requests.is_move_waiting && !requests.is_open
                });
                for key in self.change(|board| board.stop_answered(&camera_id, number, answer)) {
                    self.end(&key);
                }
                if !needs_another() {
                    break 'sending;
                }
                let least_ms = if is_move_waiting { TIME_FOR_WAITING_MOVE_MS } else { 0 };
                let repeat_ms = (sent_ms + f64::from(STOP_REPEAT_MS)).max(monotonic_ms() + f64::from(least_ms));
                due_ms = due_ms.min(repeat_ms);
            }
            if !needs_another() {
                break;
            }
            if let Some(oldest) = open_stops.first() {
                let waited_s = ((monotonic_ms() - oldest.sent_ms) / 100.0).round() / 10.0;
                self.change(|board| board.stop_answered(&camera_id, number, Err(format!("no answer within {waited_s} s"))));
            }
        }
        self.change(|board| board.end_stop(&camera_id, number));
        self.let_other_requests_go_on();
        // On its own: this repeat is aborted by the next press.
        spawn_local(async move {
            TimeoutFuture::new(OUTCOME_SHOWN_MS).await;
            self.change(|board| board.forget_outcome(&camera_id, number));
        });
    }

    pub(super) fn let_other_requests_go_on(self) {
        if !self.board.with_untracked(MovementBoard::is_any_stopping) {
            hold_back_other_requests(false);
        }
    }

    pub(super) fn with_requests<T>(self, camera_id: &str, read: impl FnOnce(&mut StopRequests) -> T) -> T {
        self.requests
            .try_update_value(|cameras| read(cameras.entry(camera_id.to_string()).or_default()))
            .expect("the requests live as long as the page")
    }
}

/// The page's own clock can be set back.
pub(super) fn monotonic_ms() -> f64 {
    web_sys::window().and_then(|window| window.performance()).expect("a browser has a performance clock").now()
}
