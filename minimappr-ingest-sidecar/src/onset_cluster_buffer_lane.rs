//! The per-buffer serial lane for onset analysis windows (plan 1A).
//!
//! Why serial: each window's clustering must see the onsets every earlier
//! window of the same buffer consumed (Python's stage remembers them right
//! after clustering). Compute runs on the DSP pool, so the result comes back
//! through the window's [`OnsetClusterLaneTicket`]: compute (plan 1B) calls
//! [`OnsetClusterLaneTicket::record_clustering_result`], and dropping the
//! last handle frees the lane for the buffer's next window. Dropping without
//! recording (a compute error, or 1B not wired) frees the lane too, so a
//! failed window can never wedge the buffer.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use minimappr_core::onset_clustering::consumed_onset_memory::ConsumedOnsetMemory;
use minimappr_core::onset_clustering::OnsetClusteringResult;

#[derive(Debug, Default)]
struct BufferLaneState {
    memory: ConsumedOnsetMemory,
    window_in_flight: bool,
}

fn lock(state: &Mutex<BufferLaneState>) -> MutexGuard<'_, BufferLaneState> {
    // A compute panic while holding the lock leaves the memory consistent
    // (remember() is the only writer), so keep using it.
    state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// One buffer's consumed-onset memory and in-flight flag.
#[derive(Debug, Default)]
pub(crate) struct OnsetClusterBufferLane {
    state: Arc<Mutex<BufferLaneState>>,
}

/// What a window needs from the lane when it is cut.
pub(crate) struct OpenedOnsetClusterLane {
    /// Remembered onsets as sample offsets from the window start.
    pub(crate) consumed_onset_samples_by_node: BTreeMap<String, Vec<i64>>,
    pub(crate) ticket: OnsetClusterLaneTicket,
}

impl OnsetClusterBufferLane {
    pub(crate) fn is_busy(&self) -> bool {
        lock(&self.state).window_in_flight
    }

    /// Marks the lane busy and snapshots the memory for a window starting at
    /// `span_start_ns`. The caller checked `is_busy()` first (single-threaded
    /// ingest owns the lane; only compute's ticket drop races it).
    pub(crate) fn open(
        &self,
        span_start_ns: i128,
        sample_rate_hz: u32,
        trigger_event_time_ns: i128,
        dedupe_ttl_seconds: f64,
    ) -> OpenedOnsetClusterLane {
        let mut state = lock(&self.state);
        state.window_in_flight = true;
        let consumed_onset_samples_by_node = state
            .memory
            .consumed_samples_relative_to(span_start_ns, sample_rate_hz);
        OpenedOnsetClusterLane {
            consumed_onset_samples_by_node,
            ticket: OnsetClusterLaneTicket {
                state: Arc::clone(&self.state),
                span_start_ns,
                sample_rate_hz,
                trigger_event_time_ns,
                dedupe_ttl_seconds,
                recorded: AtomicBool::new(false),
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn consumed_onset_times_ns(&self) -> BTreeMap<String, Vec<i128>> {
        lock(&self.state).memory.consumed_onset_times_ns()
    }
}

/// Held by the window in flight; frees the lane on drop.
#[allow(dead_code)] // The recording fields are read via compute (plan 1B).
#[derive(Debug)]
pub(crate) struct OnsetClusterLaneTicket {
    state: Arc<Mutex<BufferLaneState>>,
    span_start_ns: i128,
    sample_rate_hz: u32,
    /// Python's eviction clock for `_remember` (the trigger's packet time).
    trigger_event_time_ns: i128,
    dedupe_ttl_seconds: f64,
    recorded: AtomicBool,
}

#[allow(dead_code)] // Called by compute (plan 1B).
impl OnsetClusterLaneTicket {
    /// Remember the onsets this window consumed (Python `_remember`). Only
    /// the first call counts, so a retry cannot double-insert.
    pub(crate) fn record_clustering_result(&self, result: &OnsetClusteringResult) {
        if self.recorded.swap(true, Ordering::AcqRel) {
            return;
        }
        lock(&self.state).memory.remember(
            &result.consumed_onset_samples_by_node,
            self.span_start_ns,
            self.sample_rate_hz,
            self.trigger_event_time_ns,
            self.dedupe_ttl_seconds,
        );
    }
}

impl Drop for OnsetClusterLaneTicket {
    fn drop(&mut self) {
        lock(&self.state).window_in_flight = false;
    }
}
