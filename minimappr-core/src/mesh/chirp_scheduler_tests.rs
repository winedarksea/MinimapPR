//! Post-detection gap edge cases: a round that was never emitted serves
//! nothing, and only rounds that served a post-detection request start
//! the gap.

use super::*;
use crate::mesh::config::MeshConfig;
use crate::mesh::host_membership::SessionMembership;
use crate::mesh::host_sync_pipeline::HostSyncPipeline;
use crate::mesh::node_split_brain_tests::phone;
use crate::protocol::NodeId;

#[test]
fn a_round_not_emitted_keeps_the_post_detection_request_and_its_gap() {
    let config = ChirpSchedulerConfig::default();
    let mut scheduler = IslandChirpScheduler::default();
    scheduler.mark_round_started(0, RoundTrigger::FirstRound);
    scheduler.note_detection(10_000, &config);
    assert_eq!(scheduler.due(10_500, &config), Some(RoundTrigger::PostDetection));
    scheduler.mark_round_not_emitted(10_500, RoundTrigger::PostDetection);
    assert_eq!(scheduler.due(10_600, &config), Some(RoundTrigger::PostDetection), "still pending, gap not started");
}

/// Host level: two of three phones are listen-only, so the post-detection
/// round has too few emitters and sends nothing. Once they may emit again,
/// the still-pending request starts a round at once.
#[test]
fn a_post_detection_round_skipped_for_listen_only_phones_runs_once_they_can_emit() {
    let config = MeshConfig::default();
    let present: Vec<NodeId> = (1..=3).map(NodeId).collect();
    let mut membership = SessionMembership::default();
    for node in &present {
        membership.admit(*node, phone(), None, Vec::new(), 0.1);
    }
    let set_listen_only = |membership: &mut SessionMembership, listen_only: bool| {
        for node in &present[1..] {
            membership.members.get_mut(node).expect("admitted").listen_only = listen_only;
        }
    };
    set_listen_only(&mut membership, true);
    let mut host = HostSyncPipeline::default();
    let (messages, _) = host.tick(&present, &membership, 0, &config);
    assert!(messages.is_empty() && host.rounds_started.is_empty(), "first round has one emitter: nothing sent");
    host.note_detection(present[0], 1_000, &config);
    let (messages, _) = host.tick(&present, &membership, 1_600, &config);
    assert!(messages.is_empty(), "post-detection round has one emitter: nothing sent");
    set_listen_only(&mut membership, false);
    let (messages, _) = host.tick(&present, &membership, 1_700, &config);
    assert_eq!(messages.len(), 1, "the pending request starts a round");
    assert_eq!(host.rounds_started.last().map(|round| round.trigger), Some(RoundTrigger::PostDetection));
}

/// A stillness round with no post-detection request pending does not start
/// the gap: the next detection's round runs at its usual delay.
#[test]
fn a_round_that_served_no_post_detection_request_does_not_delay_the_next_one() {
    let config = ChirpSchedulerConfig::default();
    let mut scheduler = IslandChirpScheduler::default();
    scheduler.mark_round_started(0, RoundTrigger::FirstRound);
    scheduler.note_group_motion(false);
    scheduler.note_group_motion(true);
    assert_eq!(scheduler.due(10_000, &config), Some(RoundTrigger::GroupStopped));
    scheduler.mark_round_started(10_000, RoundTrigger::GroupStopped);
    scheduler.note_detection(10_100, &config);
    let due_ms = 10_100 + config.post_detection_round_delay_ms;
    assert!(due_ms - 10_000 < config.post_detection_round_minimum_gap_ms, "inside the gap had the stillness round counted");
    assert_eq!(scheduler.due(due_ms, &config), Some(RoundTrigger::PostDetection));
}
