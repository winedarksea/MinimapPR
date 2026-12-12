//! Bound on compute payloads queued for the DSP rayon pool.
//!
//! The ingest byte permit (`RawManifestQueueBackpressure`) is released once a
//! manifest leaves the raw channel, but each payload then carries owned audio
//! copies (solve windows, classification windows) into `spawn_fifo`. Without
//! a count bound, sustained overload grows that queue (and memory) without
//! limit and with no metric. A payload refused here is dropped and counted
//! (`IngestDiagnosticsSnapshot::compute_queue_full_drops`), never queued.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

/// Default for `--dsp-max-queued-compute-payloads`: deep enough to absorb a
/// poll batch (`pending_manifest_batch_size` 128) plus its parked releases.
pub(crate) const DEFAULT_MAX_QUEUED_COMPUTE_PAYLOADS: usize = 256;

/// Payloads dispatched to the pool whose compute closure has not finished.
#[derive(Clone, Debug)]
pub(crate) struct ComputeQueueBound {
    queued_payloads: Arc<AtomicUsize>,
    max_queued_payloads: usize,
}

/// Held by one queued payload's closure; frees its slot when dropped (the
/// sync compute phase ended, or the closure unwound).
#[derive(Debug)]
pub(crate) struct ComputeQueueSlot {
    queued_payloads: Arc<AtomicUsize>,
}

impl Drop for ComputeQueueSlot {
    fn drop(&mut self) {
        self.queued_payloads.fetch_sub(1, Ordering::AcqRel);
    }
}

impl ComputeQueueBound {
    pub(crate) fn new(max_queued_payloads: usize) -> Self {
        Self {
            queued_payloads: Arc::new(AtomicUsize::new(0)),
            max_queued_payloads: max_queued_payloads.max(1),
        }
    }

    /// A slot for one more payload, or `None` when the queue is full.
    pub(crate) fn try_acquire(&self) -> Option<ComputeQueueSlot> {
        self.queued_payloads
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |queued| {
                (queued < self.max_queued_payloads).then_some(queued + 1)
            })
            .ok()
            .map(|_| ComputeQueueSlot {
                queued_payloads: self.queued_payloads.clone(),
            })
    }

    pub(crate) fn queued_payload_count(&self) -> usize {
        self.queued_payloads.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_past_the_bound_and_frees_a_slot_on_drop() {
        let bound = ComputeQueueBound::new(2);
        let first = bound.try_acquire().expect("first slot");
        let _second = bound.try_acquire().expect("second slot");
        assert!(bound.try_acquire().is_none());
        assert_eq!(bound.queued_payload_count(), 2);
        drop(first);
        assert_eq!(bound.queued_payload_count(), 1);
        assert!(bound.try_acquire().is_some());
    }

    #[test]
    fn a_zero_bound_still_admits_one_payload() {
        let bound = ComputeQueueBound::new(0);
        let _only = bound.try_acquire().expect("one slot");
        assert!(bound.try_acquire().is_none());
    }
}
