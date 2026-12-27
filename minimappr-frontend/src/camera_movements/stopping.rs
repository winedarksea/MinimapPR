//! Sends Stop, and keeps sending it.

use super::board::{CameraLine, CameraMovement, MovementBoard, StopState};
use super::known_cameras::{with_known_cameras, KnownCameras};
use crate::api::{hold_back_other_requests, stop_ptz_node};
use futures::future::{AbortHandle, Abortable};
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;
use std::collections::HashMap;

/// A Stop can reach the server before the movement it is meant for, or get lost.
const STOP_REPEAT_MS: u32 = 1_000;
/// The server gives the camera 1.5 s. The first Stop may be lost, so the second follows soon; after
/// each one without an answer the page waits longer, or it would never hear from a slow server.
const STOP_ANSWER_LIMITS_MS: [u32; 3] = [1_800, 3_600, 7_000];
/// With `STOP_REPEAT_MS`, longer than an action can take (`ACTION_TIMEOUT_MS` in `api/alert_actions.rs`).
pub(super) const MAX_STOP_ATTEMPTS: u32 = 180;
/// Browsers may end a wait a little early.
const TIMER_TOLERANCE_MS: u32 = 20;
/// Between the answer to a Stop and the next Stop, for the server to accept a held move.
const TIME_FOR_WAITING_MOVE_MS: u32 = 600;
/// A line does not vanish at once, or a further press on Stop would hit what lies below it.
const LINGER_MS: u32 = 1_500;
/// Long enough to read "Stop confirmed" where no movement ends to show that Stop worked.
const CONFIRMED_SHOWN_MS: u32 = 5_000;

/// The Stop requests to one camera.
#[derive(Default)]
pub(super) struct StopRequests {
    pub sent_count: u32,
    /// The last one has no answer yet.
    pub is_open: bool,
    /// A held move wants to be sent as soon as none is open.
    pub is_move_waiting: bool,
    repeats: Option<AbortHandle>,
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
        self.change(|board| board.press_stop(number, camera_id, camera_name));
        self.repeat_stop(camera_id, number, None, MAX_STOP_ATTEMPTS);
    }

    pub(super) fn next_press_number(self) -> u32 {
        self.press_count.update_value(|count| *count = count.wrapping_add(1));
        self.press_count.get_value()
    }

    /// For a press that is on the board. Ends the repeats of the press before it.
    pub(super) fn repeat_stop(self, camera_id: &str, number: u32, hold_id: Option<String>, max_attempts: u32) {
        let (repeats, registration) = AbortHandle::new_pair();
        self.with_requests(camera_id, |requests| {
            if let Some(repeats_before) = requests.repeats.replace(repeats) {
                repeats_before.abort();
            }
            requests.begin();
        });
        // Before the request: it frees the connection that the request needs.
        hold_back_other_requests(true);

        let camera_id = camera_id.to_string();
        spawn_local(async move {
            let repeats = self.send_until_stopped(camera_id, number, hold_id, max_attempts);
            // Err: a further press, or a held move, took its place.
            let _ = Abortable::new(repeats, registration).await;
        });
    }

    /// One request at a time: a browser has few connections, and one that hangs keeps its own.
    /// An unanswered one is given up, but if the server has it, it stops the camera all the same.
    async fn send_until_stopped(self, camera_id: String, number: u32, hold_id: Option<String>, max_attempts: u32) {
        let needs_another = || self.board.with_untracked(|board| board.needs_another_stop(&camera_id, number));
        let mut unanswered_count = 0;
        for attempt in 1..=max_attempts {
            if attempt > 1 {
                self.with_requests(&camera_id, StopRequests::begin);
            }
            let sent_ms = monotonic_ms();
            let limit_ms = STOP_ANSWER_LIMITS_MS[unanswered_count.min(STOP_ANSWER_LIMITS_MS.len() - 1)];
            let answer = stop_ptz_node(&camera_id, hold_id.as_deref(), limit_ms).await;
            let answered_after_ms = (monotonic_ms() - sent_ms) as u32;
            // Not for an error or a refused connection: those come at once.
            if answered_after_ms + TIMER_TOLERANCE_MS >= limit_ms {
                unanswered_count += 1;
            }
            let is_move_waiting = self.with_requests(&camera_id, |requests| {
                requests.is_open = false;
                requests.is_move_waiting
            });
            for key in self.change(|board| board.stop_answered(&camera_id, number, answer)) {
                self.end(&key);
            }
            if !needs_another() {
                break;
            }
            let until_repeat_ms = STOP_REPEAT_MS.saturating_sub(answered_after_ms);
            let least_ms = if is_move_waiting { TIME_FOR_WAITING_MOVE_MS } else { 0 };
            TimeoutFuture::new(until_repeat_ms.max(least_ms)).await;
            if !needs_another() {
                break;
            }
        }
        self.change(|board| board.end_stop(&camera_id, number));
        self.let_other_requests_go_on();
        // On its own: this repeat is aborted by the next press.
        spawn_local(async move {
            TimeoutFuture::new(CONFIRMED_SHOWN_MS).await;
            self.change(|board| board.forget_confirmed_press(&camera_id, number));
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
fn monotonic_ms() -> f64 {
    web_sys::window().and_then(|window| window.performance()).expect("a browser has a performance clock").now()
}
