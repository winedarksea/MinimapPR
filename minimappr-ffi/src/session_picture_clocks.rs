//! This phone's clocks, for turning logged times into session time (see
//! the `session_picture` module notes on the conversion chain).

use minimappr_core::mesh::config::DEVICE_SAMPLE_RATE_HZ;
use minimappr_core::protocol::NodeId;

use super::SessionPictureBuilder;
use crate::mesh_device::DeviceState;

const NANOSECONDS_PER_MILLISECOND: i64 = 1_000_000;

pub(super) struct PictureClocks<'state> {
    pub(super) state: &'state DeviceState,
    pub(super) builder: &'state SessionPictureBuilder,
    /// Session time the picture is built at (None before clock lock).
    pub(super) now_session_ns: Option<i64>,
}

impl PictureClocks<'_> {
    fn session_ns_of_own_sample(&self, own_sample_index: f64) -> Option<i64> {
        let local_ns = self.state.capture_anchor.local_ns_at(own_sample_index)?;
        self.state.alignment.session_ns_at(local_ns)
    }

    pub(super) fn reference_s_of_node_sample(&self, node: NodeId, sample_index: f64) -> Option<f64> {
        let clock = self.builder.clocks.get(&node)?;
        Some(clock.mapping.reference_seconds_from_node_sample(sample_index))
    }

    fn session_ns_of_reference_s(&self, reference_s: f64, reference_node: NodeId) -> Option<i64> {
        let own = self.builder.clocks.get(&self.state.node_id)?;
        if reference_node != own.reference_node {
            return None;
        }
        self.session_ns_of_own_sample(own.mapping.node_seconds_from_reference_seconds(reference_s) * DEVICE_SAMPLE_RATE_HZ)
    }

    /// A reference time logged in `island_id` under `logged_epoch`: None on a
    /// phone in another island, or once our clock epoch has moved on (the
    /// reference it was on may no longer be ours).
    pub(super) fn session_ns_of_logged_reference_s(&self, reference_s: f64, island_id: u32, logged_epoch: Option<u32>) -> Option<i64> {
        let own = self.builder.clocks.get(&self.state.node_id)?;
        if !own.holds_logged_frame(island_id, logged_epoch) {
            return None;
        }
        self.session_ns_of_reference_s(reference_s, own.reference_node)
    }

    pub(super) fn session_ns_of_node_sample(&self, node: NodeId, sample_index: f64) -> Option<i64> {
        if node == self.state.node_id {
            return self.session_ns_of_own_sample(sample_index);
        }
        let reference_node = self.builder.clocks.get(&node)?.reference_node;
        self.session_ns_of_reference_s(self.reference_s_of_node_sample(node, sample_index)?, reference_node)
    }

    /// Seconds from a logged session-ms stamp (already session time, no
    /// clock links needed) to the picture's build time. Host and phone
    /// session clocks agree to milliseconds, so a stamp a hair ahead of
    /// this phone's "now" reads as age 0.
    pub(super) fn age_s_of_session_ms(&self, session_ms: u64) -> Option<f64> {
        let stamp_ns = i64::try_from(session_ms).ok()?.checked_mul(NANOSECONDS_PER_MILLISECOND)?;
        Some((self.now_session_ns? - stamp_ns).max(0) as f64 / super::NANOSECONDS_PER_SECOND)
    }
}
