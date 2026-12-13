//! Node rota lifecycle: the union of the old and new rota while a re-deal
//! propagates, dropping a rota for an island the node left, and a model
//! that failed to load leaving the heartbeat's model list.

use crate::mesh::clock_mapping::NodeClockMapping;
use crate::mesh::config::{MeshConfig, DEVICE_SAMPLE_RATE_HZ};
use crate::mesh::node_split_brain_tests::{announcement, phone, SilentAudio};
use crate::mesh::node_state_machine::{FieldNodeStateMachine, NodeAction, NodeInput};
use crate::protocol::mesh_messages::{ClassificationClump, ClassificationRota};
use crate::protocol::session_messages::IslandMembership;
use crate::protocol::wire_codes::SessionId;
use crate::protocol::{FieldMessage, NodeId};

const HOST: NodeId = NodeId(1);
const PHONE_A: NodeId = NodeId(2);
const PHONE_B: NodeId = NodeId(3);
const BIRDNET: u16 = 3;
const YAMNET: u16 = 4;
const ISLAND_ID: u32 = 1;
const SAMPLES_PER_MILLISECOND: u64 = 48;

fn node(node_id: NodeId, overlap_ms: u32) -> FieldNodeStateMachine {
    let mut config = MeshConfig::default();
    config.rota.rota_transition_overlap_ms = overlap_ms;
    let mut node = FieldNodeStateMachine::new(node_id, phone(), SessionId([0; 16]), HOST, config, 0);
    node.available_classifier_model_ids = vec![BIRDNET];
    node.own_clock = Some(NodeClockMapping::identity(0, 0.0));
    node
}

fn rota(epoch: u32, members: Vec<NodeId>) -> ClassificationRota {
    let config = MeshConfig::default().rota;
    ClassificationRota {
        island_id: ISLAND_ID,
        rota_epoch: epoch,
        slot_duration_milliseconds: config.slot_duration_ms,
        slot_boundary_margin_milliseconds: config.slot_boundary_margin_ms,
        clumps: vec![ClassificationClump { classifier_model_id: BIRDNET, member_node_ids: members }],
    }
}

/// Window starts every 50 ms over `[from_ms, to_ms)` that neither phone runs.
fn uncovered_windows_ms(a: &FieldNodeStateMachine, b: &FieldNodeStateMachine, from_ms: u64, to_ms: u64) -> Vec<u64> {
    (from_ms..to_ms)
        .step_by(50)
        .filter(|ms| {
            let sample = ms * SAMPLES_PER_MILLISECOND;
            !a.has_classification_duty(sample) && !b.has_classification_duty(sample)
        })
        .collect()
}

/// A re-deal that swaps the two phones' ranks: A has applied it, B not yet.
fn phones_mid_re_deal(overlap_ms: u32, applied_at_ms: u64) -> (FieldNodeStateMachine, FieldNodeStateMachine) {
    let (mut a, mut b) = (node(PHONE_A, overlap_ms), node(PHONE_B, overlap_ms));
    for phone in [&mut a, &mut b] {
        phone.apply_logged_rota(rota(1, vec![PHONE_A, PHONE_B]), 0);
    }
    a.apply_logged_rota(rota(2, vec![PHONE_B, PHONE_A]), applied_at_ms * SAMPLES_PER_MILLISECOND);
    (a, b)
}

#[test]
fn without_an_overlap_phones_on_different_epochs_leave_slots_uncovered() {
    const APPLIED_AT_MS: u64 = 60_000;
    let (a, b) = phones_mid_re_deal(0, APPLIED_AT_MS);
    assert!(!uncovered_windows_ms(&a, &b, APPLIED_AT_MS, APPLIED_AT_MS + 6_000).is_empty());
}

#[test]
fn the_transition_overlap_covers_every_window_while_the_re_deal_propagates() {
    const APPLIED_AT_MS: u64 = 60_000;
    let overlap_ms = MeshConfig::default().rota.rota_transition_overlap_ms;
    let (a, b) = phones_mid_re_deal(overlap_ms, APPLIED_AT_MS);
    // Windows that started before the switch, and those within the overlap.
    assert_eq!(uncovered_windows_ms(&a, &b, APPLIED_AT_MS - 6_000, APPLIED_AT_MS + overlap_ms as u64), Vec::<u64>::new());
    // Past the overlap A runs the new rota only: with B now on it too, exactly one owner per slot interior.
    let mut b = b;
    b.apply_logged_rota(rota(2, vec![PHONE_B, PHONE_A]), APPLIED_AT_MS * SAMPLES_PER_MILLISECOND);
    let mid_slot_ms = APPLIED_AT_MS + overlap_ms as u64 + 750 + 1_500 * 4;
    let owners = [&a, &b].iter().filter(|phone| phone.has_classification_duty(mid_slot_ms * SAMPLES_PER_MILLISECOND)).count();
    assert_eq!(owners, 1, "the old rota is dropped once the overlap has passed");
}

#[test]
fn a_node_drops_the_rota_of_an_island_it_left() {
    let overlap_ms = 0;
    let off_duty_window = |node: &FieldNodeStateMachine| (0..40).map(|slot| slot * 1_500 + 750).any(|ms| !node.has_classification_duty(ms * SAMPLES_PER_MILLISECOND));
    // Listed in another island.
    let mut moved = node(PHONE_A, overlap_ms);
    moved.apply_logged_rota(rota(1, vec![PHONE_A, PHONE_B]), 0);
    assert!(off_duty_window(&moved));
    moved.apply_logged_island_membership(&IslandMembership { island_id: ISLAND_ID + 1, membership_epoch: 2, member_node_ids: vec![PHONE_A] }, 0);
    assert!(moved.rota.current().is_none());
    assert!(!off_duty_window(&moved), "full duty once the rota's island no longer holds it");
    // Its rota's island no longer lists it.
    let mut dropped = node(PHONE_A, overlap_ms);
    dropped.apply_logged_rota(rota(1, vec![PHONE_A, PHONE_B]), 0);
    dropped.apply_logged_island_membership(&IslandMembership { island_id: ISLAND_ID, membership_epoch: 2, member_node_ids: vec![PHONE_B] }, 0);
    assert!(dropped.rota.current().is_none());
    // Its own island re-announced with it still in: the rota stays.
    let mut stayed = node(PHONE_A, overlap_ms);
    stayed.apply_logged_rota(rota(1, vec![PHONE_A, PHONE_B]), 0);
    stayed.apply_logged_island_membership(&IslandMembership { island_id: ISLAND_ID, membership_epoch: 2, member_node_ids: vec![PHONE_A, PHONE_B] }, 0);
    assert!(stayed.rota.current().is_some());
}

#[test]
fn a_model_that_failed_to_load_leaves_the_next_heartbeat() {
    let mut phone_a = node(PHONE_A, 0);
    phone_a.available_classifier_model_ids = vec![BIRDNET, YAMNET];
    phone_a.joined = true;
    phone_a.link.set_link_up(true, 0);
    let heartbeat_models = |actions: Vec<NodeAction>| {
        actions.into_iter().find_map(|action| match action {
            NodeAction::Send(outbound) => match outbound.message {
                FieldMessage::Heartbeat(heartbeat) => Some(heartbeat.available_classifier_model_ids),
                _ => None,
            },
            _ => None,
        })
    };
    let sample_now = |ms: u64| (ms as f64 / 1_000.0 * DEVICE_SAMPLE_RATE_HZ) as u64;
    assert_eq!(heartbeat_models(phone_a.handle(0, sample_now(0), NodeInput::Tick, &SilentAudio)), Some(vec![BIRDNET, YAMNET]));
    phone_a.mark_classifier_model_unavailable(YAMNET);
    // Sent on the very next tick, not a heartbeat interval later.
    assert_eq!(heartbeat_models(phone_a.handle(10, sample_now(10), NodeInput::Tick, &SilentAudio)), Some(vec![BIRDNET]));
}

#[test]
fn a_new_host_or_host_term_drops_the_old_hosts_rota() {
    let off_duty_window = |node: &FieldNodeStateMachine| (0..40).map(|slot| slot * 1_500 + 750).any(|ms| !node.has_classification_duty(ms * SAMPLES_PER_MILLISECOND));
    let receive = |node: &mut FieldNodeStateMachine, from: NodeId, message: FieldMessage| {
        node.handle(0, 0, NodeInput::MessageReceived { from, message }, &SilentAudio);
    };
    // The same host re-announcing its term keeps the rota.
    let mut same = node(PHONE_A, 0);
    same.apply_logged_rota(rota(1, vec![PHONE_A, PHONE_B]), 0);
    receive(&mut same, HOST, announcement(HOST, 0, 0));
    assert!(same.rota.current().is_some());
    // A successor (dead host's rota never withdrawn by it): dropped, full duty.
    let mut successor = node(PHONE_A, 0);
    successor.apply_logged_rota(rota(1, vec![PHONE_A, PHONE_B]), 0);
    assert!(off_duty_window(&successor));
    receive(&mut successor, PHONE_B, announcement(PHONE_B, 1, 0));
    assert!(successor.rota.current().is_none());
    assert!(!off_duty_window(&successor), "full duty until the new host deals");
    // The same host in a new term (it restarted its dealer): dropped too.
    let mut new_term = node(PHONE_A, 0);
    new_term.apply_logged_rota(rota(1, vec![PHONE_A, PHONE_B]), 0);
    receive(&mut new_term, HOST, announcement(HOST, 1, 0));
    assert!(new_term.rota.current().is_none());
}
