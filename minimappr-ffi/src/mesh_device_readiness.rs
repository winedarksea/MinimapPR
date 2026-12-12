//! Readiness answers measured outside the device lock.
//!
//! A readiness query reaches the node under the device mutex that
//! `push_capture_block` takes every 20 ms. The rolling buffer only copies
//! the window there (`NodeAction::MeasureReadinessWindow`, parked in
//! `DeviceState::pending_readiness_measurements`); the band filtering runs
//! here with the lock released, and the answer is routed under the lock
//! again, the same split as chirp detection in `finish_ready_rounds`.
//! Measurements parked by an entry point that does not finish them (link
//! changes, device status) are answered on the next tick.

use minimappr_core::mesh::node_state_machine::NodeAction;

use crate::mesh_device::{FieldDeviceAction, FieldMeshDevice};

impl FieldMeshDevice {
    pub(crate) fn answer_pending_readiness(&self, local_ns: i64, actions: &mut Vec<FieldDeviceAction>) {
        // The guard is a temporary of this statement: it is dropped before
        // any window is measured below, and the measurement only touches
        // owned copies. The lock is taken again only to route the answers.
        let pending = std::mem::take(&mut self.lock().pending_readiness_measurements);
        if pending.is_empty() {
            return;
        }
        let answers: Vec<NodeAction> = pending.into_iter().map(|window| NodeAction::Send(window.measure_into_answer())).collect();
        let mut state = self.lock();
        // Clock alignment lost meanwhile: the host times the answers out.
        let Some(session_ms) = state.session_ms(local_ns) else { return };
        actions.extend(state.apply_actions(session_ms, answers, Vec::new()));
    }
}
