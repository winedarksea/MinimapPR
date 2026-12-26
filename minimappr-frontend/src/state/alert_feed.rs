//! The alerts of the live map page: the open ones and the newest handled ones are
//! asked for separately and kept in one feed, so an alert keeps its row and its
//! selection when it is handled.

use super::Alert;
use std::collections::{HashSet, VecDeque};

/// Bounds the feed while polls fail and live events go on.
const MAX_ALERTS_IN_FEED: usize = 200;
/// The server's default for a new alert.
const STATUS_WITHOUT_ONE: &str = "sent";

pub fn alert_status(alert: &Alert) -> &str {
    alert.status.as_deref().unwrap_or(STATUS_WITHOUT_ONE)
}

/// Still waits for a person. The same statuses as `OPEN_ALERT_STATUSES` of the server.
pub fn is_open_alert(alert: &Alert) -> bool {
    matches!(alert_status(alert), "sent" | "action_failed")
}

fn without_ids_of(feed: &mut VecDeque<Alert>, answer: &[Alert]) {
    feed.retain(|shown| shown.alert_id.is_empty() || !answer.iter().any(|alert| alert.alert_id == shown.alert_id));
}

/// Show the polled open alerts in place of the open ones of the feed.
/// `changed_ids`: changed here after the answer was asked for; the feed knows them better.
pub fn replace_open_alerts(feed: &mut VecDeque<Alert>, mut open_alerts: Vec<Alert>, changed_ids: &HashSet<String>) {
    open_alerts.retain(|alert| !changed_ids.contains(&alert.alert_id));
    without_ids_of(feed, &open_alerts);
    feed.retain(|shown| !is_open_alert(shown));
    for alert in open_alerts.into_iter().rev() {
        feed.push_front(alert);
    }
}

/// Show the polled handled alerts in place of the handled ones of the feed.
/// `changed_ids`: as for the open ones.
pub fn replace_handled_alerts(
    feed: &mut VecDeque<Alert>,
    mut handled_alerts: Vec<Alert>,
    changed_ids: &HashSet<String>,
) {
    handled_alerts.retain(|alert| !changed_ids.contains(&alert.alert_id));
    without_ids_of(feed, &handled_alerts);
    feed.retain(|shown| is_open_alert(shown) || changed_ids.contains(&shown.alert_id));
    feed.extend(handled_alerts);
}

/// Put a live alert on top; the next poll sorts out what is left over.
pub fn show_live_alert(feed: &mut VecDeque<Alert>, alert: Alert) {
    without_ids_of(feed, std::slice::from_ref(&alert));
    feed.push_front(alert);
    feed.truncate(MAX_ALERTS_IN_FEED);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alerts(ids_and_statuses: &[(&str, &str)]) -> Vec<Alert> {
        ids_and_statuses
            .iter()
            .map(|(id, status)| serde_json::from_value(serde_json::json!({"id": id, "status": status})).unwrap())
            .collect()
    }

    fn ids(feed: &VecDeque<Alert>) -> Vec<&str> {
        feed.iter().map(|alert| alert.alert_id.as_str()).collect()
    }

    #[test]
    fn each_answer_replaces_its_own_part_and_an_id_occurs_once() {
        let mut feed = VecDeque::new();
        replace_handled_alerts(&mut feed, alerts(&[("done", "dismissed")]), &HashSet::new());
        replace_open_alerts(&mut feed, alerts(&[("a", "sent"), ("b", "action_failed")]), &HashSet::new());
        assert_eq!(ids(&feed), ["a", "b", "done"]);
        // Somebody else dismissed "a".
        replace_open_alerts(&mut feed, alerts(&[("b", "action_failed")]), &HashSet::new());
        replace_handled_alerts(&mut feed, alerts(&[("a", "dismissed"), ("done", "dismissed")]), &HashSet::new());
        assert_eq!(ids(&feed), ["b", "a", "done"]);
        show_live_alert(&mut feed, alerts(&[("b", "sent")]).remove(0));
        assert_eq!(ids(&feed), ["b", "a", "done"]);
    }

    #[test]
    fn an_answer_from_before_a_change_does_not_take_it_back() {
        let mut feed = VecDeque::from(alerts(&[("a", "dismissed"), ("b", "sent"), ("c", "dismissed")]));
        let changed = HashSet::from(["a".to_string(), "c".to_string()]);
        replace_open_alerts(&mut feed, alerts(&[("a", "sent"), ("b", "sent")]), &changed);
        replace_handled_alerts(&mut feed, alerts(&[("c", "acknowledged"), ("old", "dismissed")]), &changed);
        let shown: Vec<_> = feed.iter().map(|alert| (alert.alert_id.as_str(), alert_status(alert))).collect();
        assert_eq!(shown, [("b", "sent"), ("a", "dismissed"), ("c", "dismissed"), ("old", "dismissed")]);
    }

    #[test]
    fn live_alerts_without_an_id_are_kept_until_the_next_answer() {
        let mut feed = VecDeque::new();
        show_live_alert(&mut feed, alerts(&[("", "sent")]).remove(0));
        show_live_alert(&mut feed, alerts(&[("", "sent")]).remove(0));
        assert_eq!(feed.len(), 2);
        replace_open_alerts(&mut feed, alerts(&[("saved", "sent")]), &HashSet::new());
        assert_eq!(ids(&feed), ["saved"]);
    }
}
