//! The one count of nodes by health for every view.

use super::StatusTone;
use crate::node_health::NodeHealth;
use crate::panels::node_status::health_summary::nodes_by_health;
use crate::state::NodeStatus;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeCounts {
    pub online: usize,
    /// Of the online ones, those that are only a camera and hear nothing.
    pub online_cameras: usize,
    pub degraded: usize,
    pub degraded_cameras: usize,
    pub offline: usize,
    /// The server then does not say whether they are in contact.
    pub self_test_failed: usize,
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
                NodeHealth::SelfTestFailed => &mut counts.self_test_failed,
                NodeHealth::Unknown => &mut counts.unknown,
            };
            *count = nodes.len();
            let cameras = nodes.iter().filter(|node| node.is_camera_only()).count();
            match health {
                NodeHealth::Online => counts.online_cameras = cameras,
                NodeHealth::Degraded => counts.degraded_cameras = cameras,
                _ => {}
            }
        }
        counts
    }

    fn online_listeners(self) -> usize {
        self.online - self.online_cameras
    }

    /// They still send audio.
    fn degraded_listeners(self) -> usize {
        self.degraded - self.degraded_cameras
    }

    pub fn hears_nothing(self) -> bool {
        self.online_listeners() + self.degraded_listeners() == 0
    }

    /// Without one listening node online nothing is heard.
    pub fn online_tone(self) -> StatusTone {
        let has_other_nodes = self.degraded + self.offline + self.self_test_failed + self.unknown > 0;
        match (self.online_listeners(), has_other_nodes) {
            (0, false) => StatusTone::Warning,
            (0, true) if self.degraded_listeners() == 0 => StatusTone::Danger,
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
        let expected = NodeCounts { online: 2, online_cameras: 0, degraded: 1, degraded_cameras: 0, offline: 1, self_test_failed: 1, unknown: 1 };
        assert_eq!(counts(&["online", "degraded", "offline", "bit_fail", "asleep", "online"]), expected);
    }

    #[test]
    fn a_site_that_hears_nothing_is_not_fine() {
        assert_eq!(counts(&["online", "offline"]).online_tone(), StatusTone::Ok);
        assert_eq!(counts(&["offline", "offline"]).online_tone(), StatusTone::Danger);
        assert_eq!(counts(&["degraded", "offline"]).online_tone(), StatusTone::Warning);
        assert_eq!(counts(&[]).online_tone(), StatusTone::Warning);
    }

    #[test]
    fn a_camera_in_contact_hears_nothing() {
        for health in ["online", "degraded"] {
            let camera = serde_json::json!({"id": "cam", "health_status": health, "capabilities": ["ptz_camera"]});
            let sensor = serde_json::json!({"id": "n", "health_status": "offline", "capabilities": ["audio"]});
            let nodes = [camera, sensor].map(|node| serde_json::from_value(node).unwrap());
            let counts = NodeCounts::of(&nodes);
            assert_eq!((counts.online + counts.degraded, counts.offline), (1, 1));
            assert!(counts.hears_nothing(), "{health}");
            assert_eq!(counts.online_tone(), StatusTone::Danger, "{health}");
        }
    }
}
