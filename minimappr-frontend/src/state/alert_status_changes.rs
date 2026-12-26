//! Alerts that were acknowledged or dismissed on this page. An answer that was asked for
//! before such a change does not know of it yet and must not take it back.

use std::collections::HashSet;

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
pub struct AlertStatusChanges(Vec<AlertStatusChange>);

impl AlertStatusChanges {
    /// The alert is handled now.
    pub fn record(&mut self, alert_id: &str, was_open: bool, order: u64) {
        self.0.push(AlertStatusChange { alert_id: alert_id.to_string(), was_open, order });
        if self.0.len() > MAX_REMEMBERED_CHANGES {
            self.0.remove(0);
        }
    }

    pub fn ids_changed_after(&self, order: u64) -> HashSet<String> {
        self.after(order).map(|change| change.alert_id.clone()).collect()
    }

    /// How many alerts are no longer open since then.
    pub fn closed_after(&self, order: u64) -> usize {
        self.after(order).filter(|change| change.was_open).count()
    }

    fn after(&self, order: u64) -> impl Iterator<Item = &AlertStatusChange> {
        self.0.iter().filter(move |change| change.order > order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_changes_after_the_request_count_and_only_open_ones_are_closed() {
        let mut changes = AlertStatusChanges::default();
        changes.record("early", true, 1);
        changes.record("late", true, 5);
        changes.record("acknowledged before", false, 6);
        assert_eq!(changes.ids_changed_after(3), HashSet::from(["late".to_string(), "acknowledged before".to_string()]));
        assert_eq!((changes.closed_after(3), changes.closed_after(6)), (1, 0));
    }
}
