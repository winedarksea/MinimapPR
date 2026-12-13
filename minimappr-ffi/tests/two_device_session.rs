//! Two `FieldMeshDevice`s, a host and a joiner, exchange LAN envelopes in
//! memory with network delay, unrelated monotonic epochs and ±60 ppm audio
//! crystals. Every chirp they ask to play is rendered into both capture
//! streams. The session must join, run chirp rounds and report the true
//! range and audio-clock offset; a skipped emission must never mute a phone.

mod support;

use minimappr_ffi::sync_status::FieldSyncStatus;
use support::two_phone_session::{display_name_for, world, DISTANCE_M, HOST_NODE_ID, JOINER_NODE_ID, SECOND_NS, SESSION_ID, STEP_NS};

fn joiner_peer(status: &FieldSyncStatus) -> minimappr_ffi::sync_status::FieldPeerSyncStatus {
    status.peers.iter().find(|peer| peer.node_id == JOINER_NODE_ID).cloned().expect("joiner in the host's peer table")
}

#[test]
fn host_and_joiner_join_range_and_align_clocks() {
    let mut world = world([0; 16]);
    world.run_until(30 * SECOND_NS, STEP_NS);
    let host = world.phones[0].device.sync_status();
    let joiner = world.phones[1].device.sync_status();
    assert!(joiner.session_clock_aligned, "joiner never locked the session clock: {joiner:?}");
    assert!(joiner.joined, "joiner never joined: {joiner:?}");
    assert_eq!(joiner.session_id_hex, "07".repeat(16), "joiner adopts the host's session id");
    let true_session_offset_ms = (world.phones[0].monotonic_offset_ns - world.phones[1].monotonic_offset_ns) as f64 / 1e6;
    assert!((joiner.session_clock_offset_ms.unwrap() - true_session_offset_ms).abs() < 2.0, "{joiner:?}");
    assert!(host.rounds_completed >= 3, "only {} rounds: {host:?}", host.rounds_completed);
    assert!(host.muted_node_ids.is_empty(), "{host:?}");

    let peer = joiner_peer(&host);
    let range_m = peer.range_m.expect("range to the joiner");
    assert!((range_m - DISTANCE_M).abs() < 0.01, "range {range_m} m vs {DISTANCE_M} m: {host:?}");
    let [pair] = host.ranged_pairs.as_slice() else { panic!("expected one ranged pair: {:?}", host.ranged_pairs) };
    assert_eq!((pair.first_node_id, pair.second_node_id), (HOST_NODE_ID.min(JOINER_NODE_ID), HOST_NODE_ID.max(JOINER_NODE_ID)));
    assert!((pair.distance_m - range_m).abs() < 1e-9, "pair table and peer row disagree: {pair:?} vs {range_m}");
    assert!(joiner.ranged_pairs.is_empty(), "joiners run no rounds: {:?}", joiner.ranged_pairs);
    let reference_phone = if peer.reference_node_id == HOST_NODE_ID { 0 } else { 1 };
    let node_phone = 1 - reference_phone;
    let node_id = if node_phone == 1 { JOINER_NODE_ID } else { HOST_NODE_ID };
    let node_peer = host.peers.iter().find(|p| p.node_id == node_id).expect("non-reference node in the peer table");
    let truth_us = world.true_offset_s(node_phone, reference_phone, node_peer.round_reference_time_s) * 1e6;
    let measured_us = node_peer.round_clock_offset_us.expect("offset");
    assert!((measured_us - truth_us).abs() < 10.0, "offset {measured_us} µs vs truth {truth_us} µs");

    let last_round = joiner.last_local_round.expect("joiner heard a round");
    assert!(last_round.slots.iter().all(|slot| slot.detected), "{last_round:?}");
}

/// The user-set names travel in `JoinRequest` / `SessionMemberRecord` and
/// reach both pictures; `platform_name` (the config key) is untouched.
#[test]
fn both_pictures_carry_each_phones_display_name() {
    let mut world = world([0; 16]);
    world.run_until(10 * SECOND_NS, STEP_NS);
    for phone in &world.phones {
        let picture = phone.device.session_picture(phone.local_ns(world.true_now_ns));
        let mut names: Vec<(u32, Option<String>, String)> =
            picture.nodes.iter().map(|node| (node.node_id, node.display_name.clone(), node.platform_name.clone())).collect();
        names.sort();
        let mut expected = vec![
            (HOST_NODE_ID, Some(display_name_for(HOST_NODE_ID)), "synthetic".to_owned()),
            (JOINER_NODE_ID, Some(display_name_for(JOINER_NODE_ID)), "synthetic".to_owned()),
        ];
        expected.sort();
        assert_eq!(names, expected);
    }
}

#[test]
fn skipped_emission_reports_not_emitted_and_never_mutes() {
    let mut world = world(SESSION_ID);
    // Skip every joiner emission for the first part of the session.
    world.phones[1].skip_emission_ids = (1..=3).collect();
    world.run_until(25 * SECOND_NS, STEP_NS);
    let host = world.phones[0].device.sync_status();
    let joiner = world.phones[1].device.sync_status();
    assert!(world.phones[1].skipped_emissions >= 1, "no emission was skipped");
    assert!(host.muted_node_ids.is_empty(), "skipped emission muted a node: {host:?}");
    assert!(joiner.emissions_skipped >= 1);
    assert!(joiner.emissions_played >= 1, "{joiner:?}");
    assert!(joiner_peer(&host).range_m.is_some(), "rounds after the skips still range");
}

#[test]
fn joiner_with_the_wrong_session_id_is_never_admitted() {
    let mut world = world([9; 16]);
    world.run_until(8 * SECOND_NS, STEP_NS);
    let host = world.phones[0].device.sync_status();
    let joiner = world.phones[1].device.sync_status();
    assert!(!joiner.joined);
    assert!(joiner.host_node_id.is_none(), "joiner followed a host from another session");
    assert!(host.peers.is_empty());
}

/// A silent capture stall on the joiner (10 ms of audio lost, frame counter
/// still contiguous) jumps its clock offset past the silent-gap threshold.
/// In a two-phone island the stalled node cannot be left out of a re-solve
/// (one node is no island), so the round must still re-seed its filter and
/// keep ranging, not freeze the session's diagnostics for good.
#[test]
fn silent_capture_stall_in_a_two_phone_island_recovers() {
    let mut world = world(SESSION_ID);
    world.run_until(14 * SECOND_NS, STEP_NS);
    let before = joiner_peer(&world.phones[0].device.sync_status()).last_round_id;
    world.phones[1].capture_start_true_s += 0.010;
    world.run_until(40 * SECOND_NS, STEP_NS);
    let host = world.phones[0].device.sync_status();
    let peer = joiner_peer(&host);
    assert!(peer.last_round_id >= before + 4, "diagnostics froze at round {} (before stall {before}, completed {})", peer.last_round_id, host.rounds_completed);
    assert!(host.rounds_completed >= peer.last_round_id + 1 && host.rounds_completed <= peer.last_round_id + 2, "{host:?}");
    let range_m = peer.range_m.expect("range");
    assert!((range_m - DISTANCE_M).abs() < 0.01, "range {range_m} after the stall");
}

/// A label the host named reaches the joiner's picture through the event
/// log, so a joiner without that model's label file shows the name.
#[test]
fn a_host_logged_label_name_reaches_the_joiners_picture() {
    use minimappr_ffi::session_label_names::FieldSessionLabelName;
    let mut world = world([0; 16]);
    world.run_until(10 * SECOND_NS, STEP_NS);
    let drone = FieldSessionLabelName {
        label_id: minimappr_core::classifier_chain::session_label_id(5, 1).expect("drone head row"),
        common_name: "Drone".into(),
        scientific_name: "drone".into(),
        group: "Drone head".into(),
    };
    assert_eq!(world.phones[0].device.log_session_label_names(vec![drone.clone()]).unwrap(), 1);
    world.run_until(14 * SECOND_NS, STEP_NS);
    let joiner = &world.phones[1];
    let picture = joiner.device.session_picture(joiner.local_ns(world.true_now_ns));
    assert_eq!(picture.label_names, vec![drone]);
}
