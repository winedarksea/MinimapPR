//! A move that lasts while a button is held, next to Stop of the same camera.
//!
//! Any Stop that the server gets ends a held move, also a repeated one that was meant for what
//! the camera did before. So a held move starts between two Stops, and the Stop goes on until
//! the server has accepted the move.

use super::stopping::{monotonic_ms, CameraMovements, MAX_STOP_ATTEMPTS};
use crate::api::StopReason;
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use std::future::Future;

const OPEN_STOP_CHECK_MS: u32 = 20;
/// Longer than the first Stop is waited for. After this nobody expects the camera to start.
const MAX_WAIT_FOR_STOP_MS: f64 = 2_000.0;
/// The server ends a held move by itself 0.9 s after the last renewal.
const MAX_RELEASE_ATTEMPTS: u32 = 5;
const STOP_WITHOUT_ANSWER: &str = "Not moved: the camera has not confirmed the last Stop yet. Press and hold again.";
const LET_GO_TOO_EARLY: &str = "The camera was still ending its last move. Press again.";
const STOPPED_MEANWHILE: &str = "The camera was still being stopped. Press and hold again.";

impl CameraMovements {
    /// Sends the first request of a held move and gives its answer. An unconfirmed Stop ends only
    /// if the server accepts the move before the next Stop is due; otherwise the Stop wins.
    pub async fn start_held_move(
        self,
        camera_id: &str,
        hold_id: &str,
        is_held: impl Fn() -> bool,
        first_request: impl Future<Output = Result<(), String>>,
    ) -> Result<(), String> {
        let pressed_ms = monotonic_ms();
        while is_held() && self.with_requests(camera_id, |requests| {
            requests.is_move_waiting = requests.is_open;
            requests.is_open
        }) {
            if monotonic_ms() - pressed_ms > MAX_WAIT_FOR_STOP_MS {
                self.with_requests(camera_id, |requests| requests.is_move_waiting = false);
                return Err(STOP_WITHOUT_ANSWER.to_string());
            }
            TimeoutFuture::new(OPEN_STOP_CHECK_MS).await;
        }
        let stops_before = self.with_requests(camera_id, |requests| {
            requests.is_move_waiting = false;
            requests.sent_count
        });
        if !is_held() {
            return Err(LET_GO_TOO_EARLY.to_string());
        }
        first_request.await?;
        // Let go meanwhile: that was a Stop, and it goes on.
        if !is_held() {
            return Ok(());
        }
        if self.with_requests(camera_id, |requests| requests.sent_count) != stops_before {
            // It may have reached the server before or after the move.
            self.release_held_move(camera_id, hold_id);
            return Err(STOPPED_MEANWHILE.to_string());
        }
        if self.board.with_untracked(|board| board.stop_state(camera_id).is_some()) {
            self.with_requests(camera_id, |requests| requests.end_repeats());
            self.change(|board| board.give_way_to_held_move(camera_id));
            self.let_other_requests_go_on();
        }
        Ok(())
    }

    /// Ends a held move. The server takes `hold_id` for ended also when the move comes later.
    pub fn release_held_move(self, camera_id: &str, hold_id: &str) {
        let number = self.next_press_number();
        let was_stopping = self.change(|board| board.press_release(number, camera_id, camera_id));
        let max_attempts = if was_stopping { MAX_STOP_ATTEMPTS } else { MAX_RELEASE_ATTEMPTS };
        // Goes on with a press on Stop, so its repeats must not end somebody's newer move either.
        let press_id = self.with_requests(camera_id, |requests| requests.press_id.take()).filter(|_| was_stopping);
        let reason = StopReason { hold_id: Some(hold_id.to_string()), press_id };
        self.repeat_stop(camera_id, number, reason, max_attempts);
    }
}
