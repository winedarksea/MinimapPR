//! Event log replication and detection outbox tunables.

use crate::mesh::MeshMilliseconds;

/// Event log replication and the detection outbox.
#[derive(Debug, Clone, PartialEq)]
pub struct EventLogConfig {
    pub catch_up_batch_entries: usize,
    /// Resend an unechoed detection after this long (idempotent upload).
    pub outbox_resend_after_ms: MeshMilliseconds,
    /// Oldest queued detection is dropped (and counted) beyond this.
    pub outbox_capacity: usize,
    pub upload_batch_detections: usize,
    /// A node re-requests catch-up at most this often while behind.
    pub catch_up_retry_interval_ms: MeshMilliseconds,
}

impl Default for EventLogConfig {
    fn default() -> Self {
        Self {
            catch_up_batch_entries: 256,
            outbox_resend_after_ms: 4_000,
            outbox_capacity: 4_096,
            upload_batch_detections: 64,
            catch_up_retry_interval_ms: 1_000,
        }
    }
}
