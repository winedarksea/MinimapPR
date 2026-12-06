//! Firmware sequence-gap tracking across inbound payloads.
//!
//! Keys are request-supplied `(node_id, boot_session)`, so node-id churn and
//! every reboot add entries; idle streams are swept on a fixed cadence from
//! `record` (the ingest backend has no other periodic task).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::Serialize;

/// Matches the DSP worker's stale-stream purge cadence.
const SEQUENCE_TRACKER_SWEEP_INTERVAL: Duration = Duration::from_secs(60);
/// `/healthz` lists only this many worst nodes; the rest show in the counts.
pub(crate) const SEQUENCE_GAP_HEALTH_WORST_NODE_LIMIT: usize = 8;

#[derive(Clone, Debug, Default, Serialize)]
pub struct NodeSequenceGapCount {
    pub node_id: String,
    pub gap_count: u64,
}

/// Bounded health view: aggregate counts plus the worst nodes only.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SequenceTrackerSnapshot {
    /// Missing sequence numbers since start (never decreases on eviction).
    pub total_gap_count: u64,
    pub tracked_stream_count: usize,
    pub nodes_with_gaps: usize,
    /// Highest per-node gap counts (summed across boot sessions), descending.
    pub worst_node_gap_counts: Vec<NodeSequenceGapCount>,
}

#[derive(Debug)]
struct StreamHighWater {
    last_sequence: u64,
    last_record_at: Instant,
}

#[derive(Debug)]
struct SequenceTrackerInner {
    last_seen: HashMap<(String, u32), StreamHighWater>,
    per_node_gap_count: HashMap<String, u64>,
    last_sweep_at: Option<Instant>,
}

/// A *gap* means the firmware reported a sequence > expected_next; the
/// difference is added to the per-node and total counters. Reboots
/// (boot_session change) re-anchor the tracker without warning.
#[derive(Debug)]
pub(crate) struct SequenceTracker {
    inner: Mutex<SequenceTrackerInner>,
    total_gap_count: AtomicU64,
    idle_evict_after: Duration,
}

impl SequenceTracker {
    pub(crate) fn new(idle_evict_after: Duration) -> Self {
        Self {
            inner: Mutex::new(SequenceTrackerInner {
                last_seen: HashMap::new(),
                per_node_gap_count: HashMap::new(),
                last_sweep_at: None,
            }),
            total_gap_count: AtomicU64::new(0),
            idle_evict_after,
        }
    }

    /// Record the (first_sequence, last_sequence) range of a payload from
    /// `(node_id, boot_session)` and return any newly-detected gap size.
    ///
    /// Out-of-order / duplicate payloads do *not* rewind the high-water mark:
    /// prev_last=15 → late {5..8} → rewriting to 8 would make the next
    /// legitimate {16..} look like a gap of 7.
    pub(crate) fn record(
        &self,
        node_id: &str,
        boot_session: u32,
        first_sequence: u64,
        last_sequence: u64,
        now: Instant,
    ) -> u64 {
        let key = (node_id.to_string(), boot_session);
        let mut inner = self.inner.lock().expect("sequence tracker poisoned");
        let (gap, advance_high_water) = match inner.last_seen.get(&key) {
            Some(high_water) => {
                // Saturating: prev_last = u64::MAX must not overflow.
                let expected = high_water.last_sequence.saturating_add(1);
                (
                    first_sequence.saturating_sub(expected),
                    last_sequence > high_water.last_sequence,
                )
            }
            None => (0, true),
        };
        match inner.last_seen.get_mut(&key) {
            Some(high_water) => {
                high_water.last_record_at = now;
                if advance_high_water {
                    high_water.last_sequence = last_sequence;
                }
            }
            None => {
                inner.last_seen.insert(
                    key,
                    StreamHighWater {
                        last_sequence,
                        last_record_at: now,
                    },
                );
            }
        }
        if gap > 0 {
            *inner
                .per_node_gap_count
                .entry(node_id.to_string())
                .or_insert(0) += gap;
            self.total_gap_count.fetch_add(gap, Ordering::Relaxed);
        }
        let sweep_due = inner.last_sweep_at.is_none_or(|last| {
            now.saturating_duration_since(last) >= SEQUENCE_TRACKER_SWEEP_INTERVAL
        });
        if sweep_due {
            inner.last_sweep_at = Some(now);
            Self::evict_idle_locked(&mut inner, now, self.idle_evict_after);
        }
        gap
    }

    /// Drops streams idle past the TTL, and a node's gap count once none of
    /// its boot sessions remain.
    fn evict_idle_locked(
        inner: &mut SequenceTrackerInner,
        now: Instant,
        idle_evict_after: Duration,
    ) {
        inner.last_seen.retain(|_, high_water| {
            now.saturating_duration_since(high_water.last_record_at) < idle_evict_after
        });
        let SequenceTrackerInner {
            last_seen,
            per_node_gap_count,
            ..
        } = inner;
        per_node_gap_count
            .retain(|node_id, _| last_seen.keys().any(|(key_node, _)| key_node == node_id));
    }

    pub(crate) fn snapshot(&self) -> SequenceTrackerSnapshot {
        let inner = self.inner.lock().expect("sequence tracker poisoned");
        // Rank borrowed entries; only the reported rows clone their node_id.
        let mut ranked: Vec<(&String, u64)> = inner
            .per_node_gap_count
            .iter()
            .map(|(node_id, gap_count)| (node_id, *gap_count))
            .collect();
        let by_worst =
            |a: &(&String, u64), b: &(&String, u64)| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0));
        if ranked.len() > SEQUENCE_GAP_HEALTH_WORST_NODE_LIMIT {
            ranked.select_nth_unstable_by(SEQUENCE_GAP_HEALTH_WORST_NODE_LIMIT, by_worst);
            ranked.truncate(SEQUENCE_GAP_HEALTH_WORST_NODE_LIMIT);
        }
        ranked.sort_by(by_worst);
        let worst: Vec<NodeSequenceGapCount> = ranked
            .into_iter()
            .map(|(node_id, gap_count)| NodeSequenceGapCount {
                node_id: node_id.clone(),
                gap_count,
            })
            .collect();
        SequenceTrackerSnapshot {
            total_gap_count: self.total_gap_count.load(Ordering::Relaxed),
            tracked_stream_count: inner.last_seen.len(),
            nodes_with_gaps: inner.per_node_gap_count.len(),
            worst_node_gap_counts: worst,
        }
    }
}

#[cfg(test)]
#[path = "sequence_gap_tracker_tests.rs"]
mod sequence_gap_tracker_tests;
