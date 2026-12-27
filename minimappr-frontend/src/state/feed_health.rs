//! Whether each polled feed is loading, failed, and how old its data is.
//!
//! The data signals keep their last value when a poll fails, so only this can
//! tell "none" from "not loaded" and "current" from "old".

// The packages that follow 0E use the rest of this module; remove when they have.
#![allow(dead_code)]

use leptos::prelude::*;
use std::cell::Cell;

thread_local! {
    static LAST_EVENT_ORDER: Cell<u64> = const { Cell::new(0) };
}

/// Larger for each call: tells what came first where the clock may show the same time.
pub fn next_event_order() -> u64 {
    LAST_EVENT_ORDER.with(|last| {
        last.set(last.get() + 1);
        last.get()
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PolledFeed {
    Nodes,
    Tracks,
    Detections,
    OmniDetectionSummaries,
    CopStatus,
    FusionStatus,
    /// The open ones.
    Alerts,
    HandledAlerts,
    Config,
    Zones,
    Overlays,
    ZoneOccupancy,
    BirdEntities,
    Transcripts,
}

/// Order of the variants: `FeedHealthSignals` indexes by it.
const ALL_POLLED_FEEDS: [PolledFeed; 14] = [
    PolledFeed::Nodes,
    PolledFeed::Tracks,
    PolledFeed::Detections,
    PolledFeed::OmniDetectionSummaries,
    PolledFeed::CopStatus,
    PolledFeed::FusionStatus,
    PolledFeed::Alerts,
    PolledFeed::HandledAlerts,
    PolledFeed::Config,
    PolledFeed::Zones,
    PolledFeed::Overlays,
    PolledFeed::ZoneOccupancy,
    PolledFeed::BirdEntities,
    PolledFeed::Transcripts,
];

/// What a view may say about a feed.
#[derive(Clone, Debug, PartialEq)]
pub enum FeedAvailability {
    /// No answer yet. Say "loading", never "none".
    Loading,
    /// No answer ever, and the last attempt failed. Say so, never "none".
    Failed { reason: String },
    /// The last finished attempt succeeded: an empty list means "none".
    Current,
    /// Old data is still shown; the last attempt failed.
    Stale { reason: String },
}

/// A successful answer, and how many of its records had to be left out.
#[derive(Clone, Debug, PartialEq)]
pub struct FeedAnswer<T> {
    pub data: T,
    /// All that were sent, the unreadable ones too.
    pub record_count: usize,
    pub unreadable_record_count: usize,
}

impl<T> FeedAnswer<T> {
    /// An answer that is one record.
    pub fn one_record(data: T) -> Self {
        Self { data, record_count: 1, unreadable_record_count: 0 }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FeedHealth {
    pub is_loading: bool,
    /// Of the last finished attempt; stays while the next one is running.
    pub last_error: Option<String>,
    /// Browser wall clock, milliseconds.
    pub last_success_ms: Option<f64>,
    /// Records that the last answer held. The shown data changes between answers, so only
    /// this tells whether the answer was cut at its limit.
    pub answered_record_count: usize,
    /// When the running or last request was sent, and the one that the shown data answers.
    pub request_order: u64,
    pub answered_request_order: u64,
    /// Records of the last answer that are missing in the shown data.
    pub unreadable_record_count: usize,
}

impl FeedHealth {
    fn load_started(&mut self) {
        self.is_loading = true;
        self.request_order = next_event_order();
    }

    fn load_succeeded(&mut self, now_ms: f64, answered_record_count: usize, unreadable_record_count: usize) {
        *self = Self {
            is_loading: false,
            last_error: None,
            last_success_ms: Some(now_ms),
            answered_record_count,
            request_order: self.request_order,
            answered_request_order: self.request_order,
            unreadable_record_count,
        };
    }

    fn load_failed(&mut self, reason: String) {
        self.is_loading = false;
        self.last_error = Some(reason);
    }

    pub fn availability(&self) -> FeedAvailability {
        match (self.last_success_ms, &self.last_error) {
            (None, None) => FeedAvailability::Loading,
            (None, Some(reason)) => FeedAvailability::Failed { reason: reason.clone() },
            (Some(_), None) => FeedAvailability::Current,
            (Some(_), Some(reason)) => FeedAvailability::Stale { reason: reason.clone() },
        }
    }

    /// Age of the shown data; `None` when there is none.
    pub fn data_age_seconds(&self, now_ms: f64) -> Option<f64> {
        self.last_success_ms.map(|success_ms| ((now_ms - success_ms) / 1_000.0).max(0.0))
    }
}

/// One signal per feed, so a view of one feed does not rerun for the others.
#[derive(Clone, Copy)]
pub struct FeedHealthSignals([RwSignal<FeedHealth>; ALL_POLLED_FEEDS.len()]);

impl FeedHealthSignals {
    pub fn new() -> Self {
        Self(ALL_POLLED_FEEDS.map(|_| RwSignal::new(FeedHealth::default())))
    }

    pub fn of(&self, feed: PolledFeed) -> RwSignal<FeedHealth> {
        self.0[feed as usize]
    }

    /// Changes only when the availability does; the raw signal changes on each poll.
    pub fn availability(&self, feed: PolledFeed) -> Memo<FeedAvailability> {
        let health = self.of(feed);
        Memo::new(move |_| health.with(FeedHealth::availability))
    }

    pub fn record_load_started(&self, feed: PolledFeed) {
        self.of(feed).update(FeedHealth::load_started);
    }

    /// Record the outcome of a load and pass its data on.
    pub fn record_outcome<T>(
        &self,
        feed: PolledFeed,
        outcome: Result<FeedAnswer<T>, String>,
        now_ms: f64,
    ) -> Option<T> {
        match outcome {
            Ok(answer) => {
                self.of(feed).update(|health| {
                    health.load_succeeded(now_ms, answer.record_count, answer.unreadable_record_count);
                });
                Some(answer.data)
            }
            Err(reason) => {
                self.of(feed).update(|health| health.load_failed(reason));
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failure_after_a_success_keeps_the_success_time_and_marks_the_data_stale() {
        Owner::new().with(|| {
            let health = FeedHealthSignals::new();
            health.record_load_started(PolledFeed::CopStatus);
            assert_eq!(health.record_outcome(PolledFeed::CopStatus, Ok(FeedAnswer::one_record(3)), 1_000.0), Some(3));
            health.record_load_started(PolledFeed::CopStatus);
            let failed: Result<FeedAnswer<i32>, String> = Err("HTTP 503".to_string());
            assert_eq!(health.record_outcome(PolledFeed::CopStatus, failed, 4_000.0), None);

            let recorded = health.of(PolledFeed::CopStatus).get_untracked();
            assert_eq!(recorded.last_success_ms, Some(1_000.0));
            assert_eq!(recorded.last_error.as_deref(), Some("HTTP 503"));
            assert_eq!(recorded.data_age_seconds(6_000.0), Some(5.0));
            assert_eq!(recorded.availability(), FeedAvailability::Stale { reason: "HTTP 503".to_string() });
        });
    }

    #[test]
    fn a_feed_that_never_loaded_is_loading_or_failed_and_stays_failed_during_the_next_try() {
        let mut health = FeedHealth::default();
        assert_eq!(health.availability(), FeedAvailability::Loading);
        health.load_failed("HTTP 500".to_string());
        health.load_started();
        assert_eq!(health.availability(), FeedAvailability::Failed { reason: "HTTP 500".to_string() });
        health.load_succeeded(1.0, 0, 0);
        assert_eq!(health.availability(), FeedAvailability::Current);
    }

    #[test]
    fn a_change_during_a_request_is_newer_than_its_answer_and_older_than_the_next() {
        let mut health = FeedHealth::default();
        health.load_started();
        let change = next_event_order();
        health.load_succeeded(1.0, 0, 0);
        assert!(change > health.answered_request_order);
        health.load_started();
        health.load_failed("HTTP 503".to_string());
        assert!(change > health.answered_request_order, "the shown data is still the old one");
        health.load_started();
        health.load_succeeded(2.0, 0, 0);
        assert!(change < health.answered_request_order);
    }

    #[test]
    fn every_feed_has_its_own_signal() {
        for (index, feed) in ALL_POLLED_FEEDS.into_iter().enumerate() {
            assert_eq!(feed as usize, index);
        }
    }
}
