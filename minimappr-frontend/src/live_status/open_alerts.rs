//! How many alerts are open: the number of rows that the Open list shows. The server's
//! own count replaces it only when the list has loaded and is known to be incomplete;
//! else the count would tell of alerts that the reader cannot find.

use crate::api::OPEN_ALERT_LIST_LIMIT;
use crate::state::alert_feed::is_open_alert;
use crate::state::feed_health::{FeedAvailability, FeedHealth};
use crate::state::{AppState, PolledFeed};
use leptos::prelude::*;

#[derive(Clone, Debug, PartialEq)]
pub struct OpenAlertCount {
    /// `None`: not known.
    pub total: Option<usize>,
    /// There may be more than `total`.
    pub is_lower_bound: bool,
    /// Rows in the Open list.
    pub listed: usize,
    /// Whose health tells how old the total is.
    pub source: PolledFeed,
}

impl OpenAlertCount {
    fn new(listed: usize, list_health: &FeedHealth, summary_total: Option<usize>, summary_health: &FeedHealth) -> Self {
        if list_health.last_success_ms.is_none() {
            // Only what arrived live, if anything.
            let total = (listed > 0).then_some(listed);
            return Self { total, is_lower_bound: total.is_some(), listed, source: PolledFeed::Alerts };
        }
        // Not `listed`: a row dismissed here does not make a list complete that was cut.
        let has_all_rows =
            list_health.answered_record_count < OPEN_ALERT_LIST_LIMIT && list_health.unreadable_record_count == 0;
        let list_is_current = list_health.availability() == FeedAvailability::Current;
        let summary_is_current = summary_health.availability() == FeedAvailability::Current;

        match summary_total {
            Some(total) if !has_all_rows && list_is_current && summary_is_current => Self {
                // The two are asked for at different moments.
                total: Some(total.max(listed)),
                is_lower_bound: false,
                listed,
                source: PolledFeed::CopStatus,
            },
            _ => Self { total: Some(listed), is_lower_bound: !has_all_rows, listed, source: PolledFeed::Alerts },
        }
    }

    pub fn total_text(&self) -> Option<String> {
        self.total.map(|total| if self.is_lower_bound { format!("{total} or more") } else { total.to_string() })
    }

    /// What the Open list leaves out; `None` when it shows all.
    pub fn missing_rows_text(&self) -> Option<String> {
        match self.total {
            Some(total) if total > self.listed => {
                Some(format!("Shows {} of {total} open alerts. Handle some to see the others.", self.listed))
            }
            Some(_) if self.is_lower_bound => {
                Some(format!("Shows {} open alerts; there may be more.", self.listed))
            }
            _ => None,
        }
    }
}

pub fn open_alert_count_memo(state: &AppState) -> Memo<OpenAlertCount> {
    let (alerts, cop_status, status_changes) = (state.alerts, state.cop_status, state.alert_status_changes);
    let list_health = state.feed_health.of(PolledFeed::Alerts);
    let summary_health = state.feed_health.of(PolledFeed::CopStatus);
    Memo::new(move |_| {
        let listed = alerts.with(|alerts| alerts.iter().filter(|alert| is_open_alert(alert)).count());
        let summary_order = summary_health.with(|health| health.answered_request_order);
        let handled_since = status_changes.with(|changes| changes.closed_after(summary_order));
        let summary_total = cop_status.with(|status| {
            status.as_ref().map(|status| (status.open_alerts as usize).saturating_sub(handled_since))
        });
        list_health.with(|list_health| {
            summary_health.with(|summary| OpenAlertCount::new(listed, list_health, summary_total, summary))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn current() -> FeedHealth {
        FeedHealth { last_success_ms: Some(1.0), ..FeedHealth::default() }
    }

    /// The last answer was cut at the limit.
    fn cut() -> FeedHealth {
        FeedHealth { answered_record_count: OPEN_ALERT_LIST_LIMIT, ..current() }
    }

    fn failing(last_success_ms: Option<f64>) -> FeedHealth {
        FeedHealth { last_success_ms, last_error: Some("HTTP 503".to_string()), ..FeedHealth::default() }
    }

    fn text(count: &OpenAlertCount) -> Option<String> {
        count.total_text()
    }

    #[test]
    fn the_count_is_the_number_of_rows_whatever_the_summary_says() {
        let count = OpenAlertCount::new(1, &current(), Some(4), &current());
        assert_eq!((text(&count).as_deref(), count.missing_rows_text()), (Some("1"), None));
        assert_eq!(text(&OpenAlertCount::new(2, &current(), None, &failing(None))).as_deref(), Some("2"));
    }

    #[test]
    fn a_full_or_partly_unreadable_list_says_that_there_are_more() {
        let full = OpenAlertCount::new(OPEN_ALERT_LIST_LIMIT, &cut(), Some(137), &current());
        assert_eq!(text(&full).as_deref(), Some("137"));
        assert!(full.missing_rows_text().unwrap().contains("Shows 100 of 137"));
        let alone = OpenAlertCount::new(OPEN_ALERT_LIST_LIMIT, &cut(), None, &failing(None));
        assert_eq!(text(&alone).as_deref(), Some("100 or more"));
        assert!(alone.missing_rows_text().is_some());
        let unreadable = FeedHealth { unreadable_record_count: 1, ..current() };
        assert_eq!(text(&OpenAlertCount::new(2, &unreadable, Some(3), &current())).as_deref(), Some("3"));
    }

    #[test]
    fn a_list_that_was_cut_stays_incomplete_when_a_row_is_dismissed() {
        let dismissed_one = OPEN_ALERT_LIST_LIMIT - 1;
        let count = OpenAlertCount::new(dismissed_one, &cut(), Some(137), &current());
        assert_eq!(text(&count).as_deref(), Some("137"));
        let alone = OpenAlertCount::new(dismissed_one, &cut(), None, &failing(None));
        assert_eq!(text(&alone).as_deref(), Some("99 or more"));
        let all = FeedHealth { answered_record_count: dismissed_one, ..current() };
        let with_a_live_one = OpenAlertCount::new(OPEN_ALERT_LIST_LIMIT, &all, Some(99), &current());
        assert_eq!((text(&with_a_live_one).as_deref(), with_a_live_one.missing_rows_text()), (Some("100"), None));
    }

    #[test]
    fn without_the_list_no_count_is_claimed_that_the_list_does_not_show() {
        for not_loaded in [failing(None), FeedHealth::default()] {
            assert_eq!(text(&OpenAlertCount::new(0, &not_loaded, Some(99), &current())), None);
        }
        let kept = OpenAlertCount::new(3, &failing(Some(1.0)), Some(99), &current());
        assert_eq!((text(&kept).as_deref(), kept.source), (Some("3"), PolledFeed::Alerts));
        assert_eq!(kept.missing_rows_text(), None);
        let old = OpenAlertCount::new(2, &failing(Some(1.0)), None, &failing(None));
        assert_eq!((text(&old).as_deref(), old.source), (Some("2"), PolledFeed::Alerts));
        assert_eq!(text(&OpenAlertCount::new(0, &failing(None), None, &failing(None))), None);
        assert_eq!(text(&OpenAlertCount::new(0, &FeedHealth::default(), None, &FeedHealth::default())), None);
        assert_eq!(text(&OpenAlertCount::new(1, &failing(None), None, &failing(None))).as_deref(), Some("1 or more"));
    }
}
