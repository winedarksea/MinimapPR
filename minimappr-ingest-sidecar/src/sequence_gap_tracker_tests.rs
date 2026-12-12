use super::*;

const TEST_IDLE_EVICT_AFTER: Duration = Duration::from_secs(3600);

fn node_gap_count(snapshot: &SequenceTrackerSnapshot, node_id: &str) -> Option<u64> {
    snapshot
        .worst_node_gap_counts
        .iter()
        .find(|row| row.node_id == node_id)
        .map(|row| row.gap_count)
}

#[test]
fn sequence_tracker_isolates_per_node_counters() {
    let tracker = SequenceTracker::new(TEST_IDLE_EVICT_AFTER);
    let now = Instant::now();

    // node-a streams contiguously: 1, 2, 3 → no gaps.
    assert_eq!(tracker.record("node-a", 0, 1, 1, now), 0);
    assert_eq!(tracker.record("node-a", 0, 2, 2, now), 0);
    assert_eq!(tracker.record("node-a", 0, 3, 3, now), 0);
    // node-b starts fresh: no prior state, no gap.
    assert_eq!(tracker.record("node-b", 0, 100, 100, now), 0);
    // node-a drops sequences 4..=6, jumps to 7 → gap of 3 frames.
    assert_eq!(tracker.record("node-a", 0, 7, 7, now), 3);

    let snapshot = tracker.snapshot();
    assert_eq!(node_gap_count(&snapshot, "node-a"), Some(3));
    // One node's gaps must not pollute another's counter.
    assert_eq!(node_gap_count(&snapshot, "node-b"), None);
    assert_eq!(snapshot.total_gap_count, 3);

    // A reboot (new boot_session) from sequence 7 down to 1 is not a gap.
    assert_eq!(tracker.record("node-a", 1, 1, 1, now), 0);
    let snapshot = tracker.snapshot();
    assert_eq!(node_gap_count(&snapshot, "node-a"), Some(3));
    assert_eq!(snapshot.total_gap_count, 3);
}

#[test]
fn sequence_tracker_handles_multi_frame_payloads() {
    let tracker = SequenceTracker::new(TEST_IDLE_EVICT_AFTER);
    let now = Instant::now();
    assert_eq!(tracker.record("node-a", 0, 1, 4, now), 0);
    assert_eq!(tracker.record("node-a", 0, 5, 8, now), 0);
    // 9, 10, 11 missing.
    assert_eq!(tracker.record("node-a", 0, 12, 14, now), 3);
    let snapshot = tracker.snapshot();
    assert_eq!(node_gap_count(&snapshot, "node-a"), Some(3));
    assert_eq!(snapshot.total_gap_count, 3);
}

#[test]
fn sequence_tracker_out_of_order_payload_does_not_rewind_high_water() {
    let tracker = SequenceTracker::new(TEST_IDLE_EVICT_AFTER);
    let now = Instant::now();
    assert_eq!(tracker.record("node-a", 0, 1, 15, now), 0);
    // Late payload covering an already-observed range: no gap, no rewind.
    assert_eq!(tracker.record("node-a", 0, 5, 8, now), 0);
    assert_eq!(tracker.record("node-a", 0, 16, 20, now), 0);
    let snapshot = tracker.snapshot();
    assert_eq!(node_gap_count(&snapshot, "node-a"), None);
    assert_eq!(snapshot.total_gap_count, 0);
}

#[test]
fn sequence_tracker_does_not_overflow_at_u64_max() {
    let tracker = SequenceTracker::new(TEST_IDLE_EVICT_AFTER);
    let now = Instant::now();
    assert_eq!(tracker.record("node-a", 0, u64::MAX, u64::MAX, now), 0);
    assert_eq!(tracker.record("node-a", 0, u64::MAX, u64::MAX, now), 0);
}

#[test]
fn idle_streams_and_their_gap_counts_are_evicted() {
    let tracker = SequenceTracker::new(TEST_IDLE_EVICT_AFTER);
    let start = Instant::now();
    assert_eq!(tracker.record("churned-node", 0, 1, 1, start), 0);
    assert_eq!(tracker.record("churned-node", 0, 5, 5, start), 3);
    assert_eq!(tracker.record("live-node", 0, 1, 1, start), 0);

    // live-node keeps streaming past the TTL; churned-node went silent.
    let after_ttl = start + TEST_IDLE_EVICT_AFTER + SEQUENCE_TRACKER_SWEEP_INTERVAL;
    assert_eq!(tracker.record("live-node", 0, 2, 2, after_ttl), 0);

    let snapshot = tracker.snapshot();
    assert_eq!(snapshot.tracked_stream_count, 1);
    assert_eq!(snapshot.nodes_with_gaps, 0);
    assert_eq!(node_gap_count(&snapshot, "churned-node"), None);
    // The cumulative total keeps the evicted node's gaps.
    assert_eq!(snapshot.total_gap_count, 3);
}

#[test]
fn health_snapshot_lists_only_the_worst_nodes() {
    let tracker = SequenceTracker::new(TEST_IDLE_EVICT_AFTER);
    let now = Instant::now();
    let node_count = SEQUENCE_GAP_HEALTH_WORST_NODE_LIMIT as u64 * 4;
    for node_index in 0..node_count {
        let node_id = format!("node-{node_index}");
        tracker.record(&node_id, 0, 1, 1, now);
        // Gap of node_index + 1 frames.
        tracker.record(&node_id, 0, node_index + 3, node_index + 3, now);
    }
    let snapshot = tracker.snapshot();
    assert_eq!(snapshot.nodes_with_gaps, node_count as usize);
    assert_eq!(
        snapshot.worst_node_gap_counts.len(),
        SEQUENCE_GAP_HEALTH_WORST_NODE_LIMIT
    );
    assert_eq!(snapshot.worst_node_gap_counts[0].gap_count, node_count);
    assert_eq!(
        snapshot.worst_node_gap_counts[0].node_id,
        format!("node-{}", node_count - 1)
    );
}

#[test]
fn an_evicted_stream_that_reappears_re_anchors_without_a_false_gap() {
    let tracker = SequenceTracker::new(TEST_IDLE_EVICT_AFTER);
    let start = Instant::now();
    assert_eq!(tracker.record("returning-node", 0, 1, 1, start), 0);
    assert_eq!(tracker.record("returning-node", 0, 4, 4, start), 2);
    assert_eq!(tracker.record("other-node", 0, 1, 1, start), 0);
    let after_ttl = start + TEST_IDLE_EVICT_AFTER + SEQUENCE_TRACKER_SWEEP_INTERVAL;
    // Sweeps returning-node out, then it comes back far ahead in sequence.
    assert_eq!(tracker.record("other-node", 0, 2, 2, after_ttl), 0);
    assert_eq!(
        tracker.record("returning-node", 0, 1_000, 1_000, after_ttl),
        0
    );
    // Tracked again from the new anchor: its next gap counts from zero.
    assert_eq!(
        tracker.record("returning-node", 0, 1_003, 1_003, after_ttl),
        2
    );
    let snapshot = tracker.snapshot();
    assert_eq!(snapshot.tracked_stream_count, 2);
    assert_eq!(node_gap_count(&snapshot, "returning-node"), Some(2));
    assert_eq!(snapshot.total_gap_count, 4);
}

#[test]
fn a_late_arrival_of_a_gapped_sequence_is_recovered_once() {
    let tracker = SequenceTracker::new(TEST_IDLE_EVICT_AFTER);
    let now = Instant::now();
    tracker.record("node-a", 0, 1, 1, now);
    // 2..=4 missing.
    assert_eq!(tracker.record("node-a", 0, 5, 5, now), 3);
    // 3 arrives late (a retried 503), then again (a duplicate).
    assert_eq!(tracker.record("node-a", 0, 3, 3, now), 0);
    assert_eq!(tracker.record("node-a", 0, 3, 3, now), 0);
    let snapshot = tracker.snapshot();
    assert_eq!(snapshot.total_gap_count, 3);
    assert_eq!(snapshot.sequence_gap_recovered_count, 1);
    // The rest of the range, and an already-seen sequence, in one payload.
    tracker.record("node-a", 0, 1, 4, now);
    assert_eq!(tracker.snapshot().sequence_gap_recovered_count, 3);
}

#[test]
fn only_the_newest_gap_ranges_are_recoverable() {
    let tracker = SequenceTracker::new(TEST_IDLE_EVICT_AFTER);
    let now = Instant::now();
    tracker.record("node-a", 0, 1, 1, now);
    // Gaps at 2, 4, 6, ...: one more range than the per-stream window.
    let gap_count = RECOVERABLE_GAP_RANGES_PER_STREAM as u64 + 1;
    for index in 0..gap_count {
        tracker.record("node-a", 0, 3 + 2 * index, 3 + 2 * index, now);
    }
    tracker.record("node-a", 0, 2, 2, now);
    assert_eq!(tracker.snapshot().sequence_gap_recovered_count, 0, "oldest forgotten");
    tracker.record("node-a", 0, 2 * gap_count, 2 * gap_count, now);
    assert_eq!(tracker.snapshot().sequence_gap_recovered_count, 1);
}
