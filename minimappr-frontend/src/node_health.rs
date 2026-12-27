//! The health of a node: the server's values (`NodeHealthStatus`), what they are called, and the
//! style class that colours the marker, the legend and the chips alike (`styles/node-health.css`).

use crate::state::NodeStatus;

const AUDIO: &str = "audio";
const PTZ_CAMERA: &str = "ptz_camera";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NodeHealth {
    Offline,
    /// Says nothing about contact: the server reports it instead of online or offline.
    SelfTestFailed,
    Degraded,
    /// Not reported, or a value this build does not know. Never counted as online.
    #[default]
    Unknown,
    Online,
}

/// `state` as the server last had it from the camera.
pub fn camera_state_is_an_answer(state: &str) -> bool {
    !matches!(state, "" | "offline" | "error")
}

impl NodeHealth {
    /// Worst first, the order they are shown in.
    pub const BY_URGENCY: [Self; 5] =
        [Self::Offline, Self::SelfTestFailed, Self::Degraded, Self::Unknown, Self::Online];

    pub fn from_server(health: &str) -> Self {
        match health {
            "online" => Self::Online,
            "degraded" => Self::Degraded,
            "offline" => Self::Offline,
            "bit_fail" => Self::SelfTestFailed,
            _ => Self::Unknown,
        }
    }

    pub fn of(node: &NodeStatus) -> Self {
        Self::with_camera(&node.health, node.is_camera_only(), node.ptz_status.as_ref().map(|camera| camera.state.as_str()))
    }

    /// The server takes the health from heartbeats alone, and a camera that it drives sends none.
    /// So a node that is only a camera is online while the camera answers. One that also listens
    /// keeps the reported health: the answer of its camera does not mean that it is heard.
    pub fn with_camera(health: &str, is_camera_only: bool, camera_state: Option<&str>) -> Self {
        match Self::from_server(health) {
            Self::Offline if is_camera_only && camera_state.is_some_and(camera_state_is_an_answer) => Self::Online,
            reported => reported,
        }
    }

    pub fn text(self) -> &'static str {
        match self {
            Self::Online => "online",
            Self::Degraded => "degraded",
            Self::Offline => "offline",
            Self::SelfTestFailed => "self-test failed",
            Self::Unknown => "unknown",
        }
    }

    pub fn style_class(self) -> &'static str {
        match self {
            Self::Online => "node-health-online",
            Self::Degraded => "node-health-degraded",
            Self::Offline => "node-health-offline",
            Self::SelfTestFailed => "node-health-self-test-failed",
            Self::Unknown => "node-health-unknown",
        }
    }

    pub fn chip_class(self) -> String {
        format!("health-chip node-health-chip {}", self.style_class())
    }
}

pub fn is_camera_only(capabilities: &[String]) -> bool {
    let has = |capability: &str| capabilities.iter().any(|item| item == capability);
    has(PTZ_CAMERA) && !has(AUDIO)
}

impl NodeStatus {
    pub fn is_camera_only(&self) -> bool {
        self.capabilities.as_deref().is_some_and(is_camera_only)
    }

    /// The later of its last heartbeat and the last answer of its camera.
    pub fn last_contact_ns(&self) -> Option<i64> {
        self.last_seen_ns.max(self.ptz_status.as_ref().and_then(|camera| camera.last_seen_ns))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn every_value_of_the_server_is_known_and_any_other_is_not_online() {
        const SERVER_MODELS: &str = include_str!("../../minimappr/models.py");
        let (_, values) = SERVER_MODELS.split_once("class NodeHealthStatus(str, Enum):").unwrap();
        let (values, _) = values.split_once("\n\n\n").unwrap();
        let values: Vec<&str> = values.lines().filter_map(|line| line.split_once(" = \"")?.1.split('"').next()).collect();
        assert!(values.contains(&"online"));
        for value in values {
            assert_ne!(NodeHealth::from_server(value), NodeHealth::Unknown, "{value}");
        }
        assert_eq!(NodeHealth::from_server("asleep"), NodeHealth::Unknown);
    }

    #[test]
    fn a_camera_that_answers_is_not_offline_for_want_of_heartbeats() {
        let node = |capabilities: &[&str], state: &str| -> NodeStatus {
            serde_json::from_value(serde_json::json!({
                "id": "cam", "health_status": "offline", "capabilities": capabilities,
                "ptz_status": {"state": state, "last_seen_ns": 7},
            }))
            .unwrap()
        };
        assert_eq!(NodeHealth::of(&node(&["ptz_camera"], "idle")), NodeHealth::Online);
        assert_eq!(NodeHealth::of(&node(&["ptz_camera"], "error")), NodeHealth::Offline);
        assert_eq!(NodeHealth::of(&node(&["ptz_camera"], "offline")), NodeHealth::Offline);
        assert_eq!(NodeHealth::of(&node(&["ptz_camera", "audio"], "idle")), NodeHealth::Offline);
        assert_eq!(node(&["ptz_camera"], "idle").last_contact_ns(), Some(7));
    }

    #[test]
    fn every_health_has_a_colour_of_its_own() {
        const STYLES: &str = include_str!("../styles/node-health.css");
        let colours: HashSet<&str> = NodeHealth::BY_URGENCY
            .into_iter()
            .map(|health| {
                let (_, rule) = STYLES.split_once(&format!(".{} {{", health.style_class())).unwrap();
                let (_, colour) = rule.split_once("--node-health-color: ").unwrap();
                colour.split_once(';').unwrap().0
            })
            .collect();
        assert_eq!(colours.len(), NodeHealth::BY_URGENCY.len());
    }
}
