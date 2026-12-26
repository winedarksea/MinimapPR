//! Alerts that were acknowledged or dismissed on this page. An answer that was asked for
//! before such a change does not know of it yet and must not take it back.

use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenAlertSummary {
    pub total: usize,
    /// When it was asked for, see `next_event_order`.
    pub request_order: u64,
}

/// Only the changes of the last seconds matter.
const MAX_REMEMBERED_CHANGES: usize = 200;

#[derive(Clone, Debug, PartialEq)]
struct AlertStatusChange {
    alert_id: String,
    was_open: bool,
    /// See `next_event_order`.
    order: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AlertStatusChanges {
    /// Whether each alert was open when its change was sent. By the time of the answer the
    /// list may have dropped it already.
    was_open_by_sent_id: HashMap<String, bool>,
    answered: Vec<AlertStatusChange>,
}

impl AlertStatusChanges {
    /// The change goes to the server, which may store it long before it answers.
    pub fn sent(&mut self, alert_id: &str, is_open: bool) {
        self.was_open_by_sent_id.insert(alert_id.to_string(), is_open);
    }

    /// The server said yes: the alert is handled now.
    pub fn confirmed(&mut self, alert_id: &str, order: u64) {
        let was_open = self.was_open_by_sent_id.remove(alert_id).unwrap_or(false);
        self.answered.push(AlertStatusChange { alert_id: alert_id.to_string(), was_open, order });
        if self.answered.len() > MAX_REMEMBERED_CHANGES {
            self.answered.remove(0);
        }
    }

    /// Refused, or nobody knows: the next answers show what the server has.
    pub fn not_confirmed(&mut self, alert_id: &str) {
        self.was_open_by_sent_id.remove(alert_id);
    }

    /// Whether a count that was asked for at `order` and arrives now may or may not have a change in it.
    pub fn may_be_in_answer_asked_at(&self, order: u64) -> bool {
        !self.was_open_by_sent_id.is_empty() || self.after(order).next().is_some()
    }

    pub fn ids_changed_after(&self, order: u64) -> HashSet<String> {
        self.after(order).map(|change| change.alert_id.clone()).collect()
    }

    /// How many alerts are no longer open since then.
    pub fn closed_after(&self, order: u64) -> usize {
        self.after(order).filter(|change| change.was_open).count()
    }

    fn after(&self, order: u64) -> impl Iterator<Item = &AlertStatusChange> {
        self.answered.iter().filter(move |change| change.order > order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_changes_after_the_request_count_and_only_open_ones_are_closed() {
        let mut changes = AlertStatusChanges::default();
        for (alert_id, is_open, order) in [("early", true, 1), ("late", true, 5), ("acknowledged before", false, 6)] {
            changes.sent(alert_id, is_open);
            changes.confirmed(alert_id, order);
        }
        assert_eq!(changes.ids_changed_after(3), HashSet::from(["late".to_string(), "acknowledged before".to_string()]));
        assert_eq!((changes.closed_after(3), changes.closed_after(6)), (1, 0));
    }

    #[test]
    fn a_count_is_doubtful_while_a_change_overlaps_its_request() {
        let mut changes = AlertStatusChanges::default();
        assert!(!changes.may_be_in_answer_asked_at(1));
        changes.sent("a", true);
        assert!(changes.may_be_in_answer_asked_at(2), "stored perhaps, and not answered yet");
        changes.confirmed("a", 3);
        assert!(changes.may_be_in_answer_asked_at(2));
        assert!(!changes.may_be_in_answer_asked_at(4));
        changes.sent("b", true);
        changes.not_confirmed("b");
        assert!(!changes.may_be_in_answer_asked_at(4));
        assert_eq!(changes.closed_after(3), 0);
    }
}
