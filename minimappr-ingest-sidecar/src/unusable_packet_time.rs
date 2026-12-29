//! Uploads whose packet times cannot be stored are timed by their receipt
//! (rule and reasons: `minimappr_core::unusable_packet_time`).

use std::{
    collections::HashSet,
    sync::{Mutex, PoisonError},
};

use tracing::{info, warn};

use crate::envelope::CaptureEnvelope;

const NANOSECONDS_PER_SECOND: u128 = 1_000_000_000;

/// Nodes warned about, each once until it sends usable times again.
#[derive(Debug, Default)]
pub(crate) struct UnusablePacketTimeLog {
    affected_node_ids: Mutex<HashSet<String>>,
}

impl UnusablePacketTimeLog {
    pub(crate) fn note_upload(&self, envelope: &CaptureEnvelope) {
        let node_id = envelope.node_id.as_str();
        let mut affected_node_ids = self
            .affected_node_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match envelope.unusable_packet_time_ns {
            Some(packet_time_ns) => {
                if affected_node_ids.insert(node_id.to_string()) {
                    warn!(
                        node_id,
                        packet_time_ns,
                        "Node sent an unusable packet time; timing its audio by receipt, \
                         without cross-node localization, until its clock is right"
                    );
                }
            }
            None => {
                if affected_node_ids.remove(node_id) {
                    info!(node_id, "Node sends usable packet times again");
                }
            }
        }
    }
}

/// Replaces an unusable first-frame time: the upload ended when it arrived.
/// Python needs a `toa_ns` to deliver a render that has no solve.
pub(crate) fn time_first_frame_by_receipt(envelope: &mut CaptureEnvelope, received_ns: u128) {
    if !envelope.first_frame_time_unusable {
        return;
    }
    let sample_count = u128::from(envelope.sample_count.unwrap_or(0));
    let sample_rate_hz = u128::from(envelope.sample_rate_hz.unwrap_or(0).max(1));
    let duration_ns = sample_count.saturating_mul(NANOSECONDS_PER_SECOND) / sample_rate_hz;
    envelope.toa_ns = u64::try_from(received_ns.saturating_sub(duration_ns)).ok();
    envelope.tor_ns = None;
}
