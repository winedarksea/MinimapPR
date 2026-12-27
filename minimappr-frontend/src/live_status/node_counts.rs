//! The one count of nodes by health for every view.

use super::StatusTone;
use crate::panels::node_status::health_summary::{nodes_by_health, NodeHealth};
use crate::state::NodeStatus;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeCounts {
    pub online: usize,
    pub degraded: usize,
    pub offline: usize,
    pub unknown: usize,
}

impl NodeCounts {
    pub fn of(nodes: &[NodeStatus]) -> Self {
        let mut counts = Self::default();
        for (health, nodes) in nodes_by_health(nodes) {
            let count = match health {
                NodeHealth::Online => &mut counts.online,
                NodeHealth::Degraded => &mut counts.degraded,
                NodeHealth::Offline => &mut counts.offline,
                NodeHealth::Unknown => &mut counts.unknown,
            };
            *count = nodes.len();
        }
        counts
    }

    /// Degraded nodes still send audio.
    pub fn hears_nothing(self) -> bool {
        self.online + self.degraded == 0
    }

    /// Without one node online nothing is heard.
    pub fn online_tone(self) -> StatusTone {
        let has_other_nodes = self.degraded + self.offline + self.unknown > 0;
        match (self.online, has_other_nodes) {
            (0, false) => StatusTone::Warning,
            (0, true) if self.degraded == 0 => StatusTone::Danger,
            (0, true) => StatusTone::Warning,
            _ => StatusTone::Ok,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(healths: &[&str]) -> NodeCounts {
        let nodes: Vec<NodeStatus> = healths
            .iter()
            .map(|health| serde_json::from_value(serde_json::json!({"id": "n", "health_status": health})).unwrap())
            .collect();
        NodeCounts::of(&nodes)
    }

    #[test]
    fn every_node_is_counted_once_and_an_unknown_health_is_not_online() {
        let expected = NodeCounts { online: 2, degraded: 1, offline: 1, unknown: 1 };
        assert_eq!(counts(&["online", "degraded", "offline", "asleep", "online"]), expected);
    }

    #[test]
    fn a_site_that_hears_nothing_is_not_fine() {
        assert_eq!(counts(&["online", "offline"]).online_tone(), StatusTone::Ok);
        assert_eq!(counts(&["offline", "offline"]).online_tone(), StatusTone::Danger);
        assert_eq!(counts(&["degraded", "offline"]).online_tone(), StatusTone::Warning);
        assert_eq!(counts(&[]).online_tone(), StatusTone::Warning);
    }
}
