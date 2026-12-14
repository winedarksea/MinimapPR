//! When an acoustic island (phones sharing one clock domain) runs a chirp
//! round, i.e. a round of ranging/clock-sync chirps. Times are the host's
//! coarse session clock in milliseconds.
//!
//! Silent until needed: a slow heartbeat round keeps drift tracked and
//! finds islands back in earshot; a round runs at once when the group stops
//! walking, once right after a detection (post-detection rounds spaced by
//! `post_detection_round_minimum_gap_ms`), and soon after any clock in
//! the island is invalidated. Periodic adds a fixed cadence on top.

use super::config::{ChirpScheduleMode, ChirpSchedulerConfig};
use super::MeshMilliseconds;

/// Why a round was started (diagnostics and tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundTrigger {
    FirstRound,
    Heartbeat,
    Periodic,
    PostDetection,
    GroupStopped,
    ClockInvalid,
    /// A joiner, returning or lone node has not chirped in a round yet.
    NewMember,
}

#[derive(Debug, Clone, Default)]
pub struct IslandChirpScheduler {
    last_round_started_ms: Option<MeshMilliseconds>,
    last_triggered_round_ms: Option<MeshMilliseconds>,
    post_detection_due_ms: Option<MeshMilliseconds>,
    /// Last round that served a post-detection request.
    last_post_detection_round_ms: Option<MeshMilliseconds>,
    group_stopped_pending: bool,
    clock_invalid_pending: bool,
    group_was_still: bool,
    fresh_clock_domain_pending: bool,
}

impl IslandChirpScheduler {
    pub fn note_detection(&mut self, now_ms: MeshMilliseconds, config: &ChirpSchedulerConfig) {
        if self.post_detection_due_ms.is_none() {
            self.post_detection_due_ms = Some(now_ms + config.post_detection_round_delay_ms);
        }
    }

    pub fn note_group_motion(&mut self, group_is_still: bool) {
        if group_is_still && !self.group_was_still {
            self.group_stopped_pending = true;
        }
        self.group_was_still = group_is_still;
    }

    pub fn note_clock_invalid(&mut self) {
        self.clock_invalid_pending = true;
    }

    /// A merge or split started a fresh clock domain with no models yet:
    /// survey it at once rather than waiting for the next heartbeat.
    pub fn note_fresh_clock_domain(&mut self) {
        self.fresh_clock_domain_pending = true;
    }

    fn triggered_gap_elapsed(&self, now_ms: MeshMilliseconds, config: &ChirpSchedulerConfig) -> bool {
        self.last_triggered_round_ms
            .is_none_or(|last| now_ms.saturating_sub(last) >= config.triggered_round_minimum_gap_ms)
    }

    fn post_detection_gap_elapsed(&self, now_ms: MeshMilliseconds, config: &ChirpSchedulerConfig) -> bool {
        self.last_post_detection_round_ms
            .is_none_or(|last| now_ms.saturating_sub(last) >= config.post_detection_round_minimum_gap_ms)
    }

    /// The trigger for a round due now, if any.
    pub fn due(&self, now_ms: MeshMilliseconds, config: &ChirpSchedulerConfig) -> Option<RoundTrigger> {
        let Some(last) = self.last_round_started_ms else {
            return Some(RoundTrigger::FirstRound);
        };
        let since_last = now_ms.saturating_sub(last);
        if self.fresh_clock_domain_pending {
            return Some(RoundTrigger::ClockInvalid);
        }
        if self.post_detection_due_ms.is_some_and(|due| now_ms >= due) && self.post_detection_gap_elapsed(now_ms, config) {
            return Some(RoundTrigger::PostDetection);
        }
        if self.triggered_gap_elapsed(now_ms, config) {
            if self.group_stopped_pending {
                return Some(RoundTrigger::GroupStopped);
            }
            if self.clock_invalid_pending {
                return Some(RoundTrigger::ClockInvalid);
            }
        }
        if config.mode == ChirpScheduleMode::Periodic
            && since_last >= config.periodic_round_interval_ms
        {
            return Some(RoundTrigger::Periodic);
        }
        (since_last >= config.heartbeat_round_interval_ms).then_some(RoundTrigger::Heartbeat)
    }

    /// A due round sent nothing (too few phones may emit). Other triggers
    /// are consumed as by a started round, so the host does not retry them
    /// every tick; a post-detection request stays pending and its gap is
    /// not restarted, since no chirp served it.
    pub fn mark_round_not_emitted(&mut self, now_ms: MeshMilliseconds, trigger: RoundTrigger) {
        let (pending_request, last_served_ms) = (self.post_detection_due_ms, self.last_post_detection_round_ms);
        self.mark_round_started(now_ms, trigger);
        self.post_detection_due_ms = pending_request;
        self.last_post_detection_round_ms = last_served_ms;
    }

    pub fn mark_round_started(&mut self, now_ms: MeshMilliseconds, trigger: RoundTrigger) {
        self.last_round_started_ms = Some(now_ms);
        match trigger {
            RoundTrigger::PostDetection => {
                self.post_detection_due_ms = None;
                self.last_post_detection_round_ms = Some(now_ms);
            }
            RoundTrigger::GroupStopped => {
                self.group_stopped_pending = false;
                self.last_triggered_round_ms = Some(now_ms);
            }
            RoundTrigger::ClockInvalid => {
                self.clock_invalid_pending = false;
                self.last_triggered_round_ms = Some(now_ms);
            }
            _ => {}
        }
        // Any round also serves pending triggers it overlaps; serving a
        // post-detection request restarts its gap.
        if self.post_detection_due_ms.is_some_and(|due| due <= now_ms) {
            self.post_detection_due_ms = None;
            self.last_post_detection_round_ms = Some(now_ms);
        }
        self.clock_invalid_pending = false;
        self.fresh_clock_domain_pending = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silent_schedule_runs_heartbeat_detection_and_stillness_rounds() {
        let config = ChirpSchedulerConfig::default();
        let mut scheduler = IslandChirpScheduler::default();
        assert_eq!(scheduler.due(0, &config), Some(RoundTrigger::FirstRound));
        scheduler.mark_round_started(0, RoundTrigger::FirstRound);
        assert_eq!(scheduler.due(10_000, &config), None);
        scheduler.note_detection(10_000, &config);
        assert_eq!(scheduler.due(10_600, &config), Some(RoundTrigger::PostDetection));
        scheduler.mark_round_started(10_600, RoundTrigger::PostDetection);
        scheduler.note_group_motion(false);
        scheduler.note_group_motion(true);
        assert_eq!(scheduler.due(11_000, &config), Some(RoundTrigger::GroupStopped));
        scheduler.mark_round_started(11_000, RoundTrigger::GroupStopped);
        assert_eq!(scheduler.due(11_000 + 90_000, &config), Some(RoundTrigger::Heartbeat));
    }

    /// A steady chorus: a detection every 200 ms for a minute. Post-detection
    /// rounds start no closer than the gap, and a detection inside the gap
    /// still gets its round once the gap ends.
    #[test]
    fn a_chorus_of_detections_spaces_post_detection_rounds_by_the_gap() {
        const DETECTION_SPACING_MS: MeshMilliseconds = 200;
        const CHORUS_END_MS: MeshMilliseconds = 60_000;
        let config = ChirpSchedulerConfig::default();
        let mut scheduler = IslandChirpScheduler::default();
        scheduler.mark_round_started(0, RoundTrigger::FirstRound);
        let mut post_detection_round_starts = Vec::new();
        let mut now_ms = 1_000;
        while now_ms <= CHORUS_END_MS {
            scheduler.note_detection(now_ms, &config);
            if let Some(trigger) = scheduler.due(now_ms, &config) {
                scheduler.mark_round_started(now_ms, trigger);
                if trigger == RoundTrigger::PostDetection {
                    post_detection_round_starts.push(now_ms);
                }
            }
            now_ms += DETECTION_SPACING_MS;
        }
        assert!(post_detection_round_starts.len() >= 2, "{post_detection_round_starts:?}");
        for pair in post_detection_round_starts.windows(2) {
            assert!(pair[1] - pair[0] >= config.post_detection_round_minimum_gap_ms, "rounds too close: {post_detection_round_starts:?}");
        }
        let first_round_ms = post_detection_round_starts[0];
        let first_due_ms = 1_000 + config.post_detection_round_delay_ms;
        assert!(first_round_ms - first_due_ms < DETECTION_SPACING_MS, "the first detection's round is not delayed by the gap: {first_round_ms}");
        let last_round_ms = *post_detection_round_starts.last().expect("rounds ran");
        assert!(CHORUS_END_MS - last_round_ms < config.post_detection_round_minimum_gap_ms + DETECTION_SPACING_MS, "the chorus kept getting rounds");
    }
}

#[cfg(test)]
#[path = "chirp_scheduler_tests.rs"]
mod gap_tests;
