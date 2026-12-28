//! The health of a node: the server's values (`NodeHealthStatus`), what they are called, and the
//! style class that gives marker, legend and chips its colour and symbol (`styles/node-health.css`).

use crate::state::NodeStatus;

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
        Self::from_server(&node.health)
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

impl NodeStatus {
    /// The server refuses it for sensors in contact, which would come back with their next
    /// heartbeat. A camera does not come back by itself.
    pub fn can_be_deleted(&self) -> bool {
        let is_in_contact = match NodeHealth::of(self) {
            NodeHealth::Online | NodeHealth::Degraded => true,
            NodeHealth::Offline => false,
            NodeHealth::SelfTestFailed | NodeHealth::Unknown => self.in_contact.unwrap_or(false),
        };
        self.is_camera_only() || !is_in_contact
    }

    /// It hears nothing, and its contact is that of its camera (`minimappr/core/node_contact.py`).
    pub fn is_camera_only(&self) -> bool {
        self.has_capability(PTZ_CAMERA) && self.capabilities.as_ref().is_some_and(|all| all.len() == 1)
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
    fn every_health_has_a_colour_and_a_symbol_of_its_own() {
        const STYLES: &str = include_str!("../styles/node-health.css");
        for property in ["--node-health-color: ", "--node-health-symbol: "] {
            let values: HashSet<&str> = NodeHealth::BY_URGENCY
                .into_iter()
                .map(|health| {
                    let (_, rule) = STYLES.split_once(&format!(".{} {{", health.style_class())).unwrap();
                    let (rule, _) = rule.split_once("\n}").unwrap();
                    rule.split_once(property).unwrap().1.lines().next().unwrap()
                })
                .collect();
            assert_eq!(values.len(), NodeHealth::BY_URGENCY.len(), "{property}");
        }
    }
}
