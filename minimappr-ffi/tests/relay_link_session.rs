//! `FieldRelayLink` end to end through an in-memory relay: three phones
//! (host + two code joiners) form a sealed session whose `FieldMeshDevice`s
//! run unchanged on tunnelled LAN envelopes; a clip-sized bulk envelope is
//! chunked past the relay's frame cap and reassembled; five wrong codes
//! retire a code and a re-issued one works; a dropped socket resumes.

mod relay_link_support;

use minimappr_ffi::lan_envelope::{LanEnvelope, LanPayload};
use minimappr_ffi::mesh_device::{FieldDeviceAction, FieldDeviceSetup, FieldMeshDevice, FieldSessionTransport};
use minimappr_ffi::mesh_tuning::default_field_mesh_tuning;
use minimappr_ffi::relay_link::FieldRelayLink;
use minimappr_ffi::relay_link_types::{default_field_relay_link_tuning, FieldRelayLinkEvent};
use minimappr_ffi::reportable_sound_category_ffi::FieldReportableSoundCategory;
use minimappr_ffi::sync_status::FieldDeviceRole;
use minimappr_relay_wire::RelayRole;
use relay_link_support::{InMemoryRelay, BENCH_RELAY_LIMITS};

const SESSION_ID: [u8; 16] = [0x3C; 16];
const HOST_NODE_ID: u32 = 0x1111_0001;
const FIRST_JOINER_NODE_ID: u32 = 0x2222_0002;
const SECOND_JOINER_NODE_ID: u32 = 0x3333_0003;
const LOOKUP_CODE: &str = "K7QX";
const CODE_EXPIRES_AT_UNIX_MS: u64 = 1_000_000;
const STEP_MS: u64 = 10;
const NS_PER_MS: i64 = 1_000_000;
/// Larger than the relay's 64 KiB frame cap, as a FLAC clip can be.
const CLIP_SIZED_ENVELOPE_PAYLOAD_BYTES: usize = 100_000;

fn host_link() -> FieldRelayLink {
    FieldRelayLink::new_host(HOST_NODE_ID, SESSION_ID.to_vec(), default_field_relay_link_tuning(), 1).expect("host link")
}

fn joiner_link(node_id: u32, typed_code: &str) -> FieldRelayLink {
    FieldRelayLink::new_joiner(node_id, SESSION_ID.to_vec(), typed_code.into(), default_field_relay_link_tuning(), 1).expect("joiner link")
}

fn wrong_code_for(right_code: &str) -> String {
    let (lookup, secret) = right_code.split_once('-').expect("LOOKUP-SECRET");
    let wrong_secret: String = secret.chars().map(|digit| if digit == '0' { '1' } else { '0' }).collect();
    format!("{lookup}-{wrong_secret}")
}

fn envelope_from(sender_node_id: u32, recipient_node_id: u32, payload_bytes: usize) -> Vec<u8> {
    let payload = LanPayload::FieldFrame((0..payload_bytes).map(|index| (index * 7 % 253) as u8).collect());
    LanEnvelope { sender_node_id, recipient_node_id, sender_sequence: 1, payload }.encode()
}

fn received_envelopes(events: &[FieldRelayLinkEvent]) -> Vec<Vec<u8>> {
    events
        .iter()
        .filter_map(|event| match event {
            FieldRelayLinkEvent::EnvelopeReceived { envelope } => Some(envelope.clone()),
            _ => None,
        })
        .collect()
}

/// Host plus joiners with the right code, all link-ready.
fn ready_session(joiner_node_ids: &[u32]) -> (InMemoryRelay, String) {
    let mut relay = InMemoryRelay::new(BENCH_RELAY_LIMITS);
    let host = host_link();
    let code = host.host_install_join_code(LOOKUP_CODE.into(), CODE_EXPIRES_AT_UNIX_MS).unwrap().display_text;
    relay.attach(RelayRole::Host, host);
    for node_id in joiner_node_ids {
        relay.attach(RelayRole::Node, joiner_link(*node_id, &code));
    }
    relay.pump(0);
    for node_id in joiner_node_ids {
        let events = relay.take_events(*node_id);
        assert!(events.contains(&FieldRelayLinkEvent::JoinCodeAccepted), "{events:?}");
        assert!(events.contains(&FieldRelayLinkEvent::LinkReadyChanged { ready: true }), "{events:?}");
    }
    relay.take_events(HOST_NODE_ID);
    (relay, code)
}

fn device(node_id: u32, role: FieldDeviceRole) -> FieldMeshDevice {
    let setup = FieldDeviceSetup {
        node_id,
        session_id: SESSION_ID.to_vec(),
        role,
        platform_name: "synthetic".into(),
        app_version: "test".into(),
        can_classify: false,
        can_emit_chirps: true,
        reportable_sound_categories: vec![FieldReportableSoundCategory::Birds],
        rolling_buffer_seconds: 20,
        display_name: Some(format!("Phone {node_id}")),
        transport: Some(FieldSessionTransport::CloudRelay),
        available_classifier_model_ids: vec![3],
    };
    FieldMeshDevice::new(setup, default_field_mesh_tuning(), 0, None).expect("device")
}

/// Device actions to the relay link; chirps are reported unplayed (no audio here).
fn forward_actions(device: &FieldMeshDevice, link: &FieldRelayLink, actions: Vec<FieldDeviceAction>, now_ms: u64) {
    for action in actions {
        match action {
            FieldDeviceAction::SendEnvelope { recipient_node_id, envelope, is_bulk_traffic } => {
                link.queue_envelope(recipient_node_id, envelope, is_bulk_traffic, now_ms).expect("queue envelope")
            }
            FieldDeviceAction::EmitChirp { emission_id, emit_at_local_ns, .. } => {
                device.report_chirp_emission_outcome(emission_id, false, emit_at_local_ns)
            }
            FieldDeviceAction::UserNotice { .. } | FieldDeviceAction::HostRoleChanged { .. } | FieldDeviceAction::RescoreSourceWindow { .. } => {}
        }
    }
}

#[test]
fn three_devices_join_one_sealed_session_through_the_relay() {
    let node_ids = [HOST_NODE_ID, FIRST_JOINER_NODE_ID, SECOND_JOINER_NODE_ID];
    let devices: Vec<FieldMeshDevice> = node_ids
        .iter()
        .map(|node_id| device(*node_id, if *node_id == HOST_NODE_ID { FieldDeviceRole::Host } else { FieldDeviceRole::Joiner }))
        .collect();
    let (mut relay, _code) = ready_session(&node_ids[1..]);
    for (device, node_id) in devices.iter().zip(node_ids).skip(1) {
        let actions = device.set_transport_link_up(0, true);
        forward_actions(device, relay.link(node_id), actions, 0);
    }
    let mut now_ms = 0;
    while now_ms < 15_000 {
        now_ms += STEP_MS;
        let local_ns = now_ms as i64 * NS_PER_MS;
        for (device, node_id) in devices.iter().zip(node_ids) {
            let actions = device.tick(local_ns);
            forward_actions(device, relay.link(node_id), actions, now_ms);
        }
        relay.pump(now_ms);
        // Inbound envelopes produce replies; settle them within the step.
        loop {
            let mut delivered_any = false;
            for (device, node_id) in devices.iter().zip(node_ids) {
                for event in relay.take_events(node_id) {
                    let actions = match event {
                        FieldRelayLinkEvent::EnvelopeReceived { envelope } => device.receive_envelope(local_ns, envelope).expect("receive"),
                        FieldRelayLinkEvent::LinkReadyChanged { ready } => device.set_transport_link_up(local_ns, ready),
                        _ => Vec::new(),
                    };
                    delivered_any = true;
                    forward_actions(device, relay.link(node_id), actions, now_ms);
                }
            }
            relay.pump(now_ms);
            if !delivered_any {
                break;
            }
        }
    }
    for (device, node_id) in devices.iter().zip(node_ids) {
        let status = device.sync_status();
        assert!(status.joined, "{node_id:#x} never joined: {status:?}");
        assert!(!status.transport_unsealed, "relay sessions are sealed");
        let mut picture_node_ids: Vec<u32> = device.session_picture(now_ms as i64 * NS_PER_MS).nodes.iter().map(|node| node.node_id).collect();
        picture_node_ids.sort_unstable();
        assert_eq!(picture_node_ids, { let mut ids = node_ids.to_vec(); ids.sort_unstable(); ids });
        let link_status = relay.link(node_id).status();
        assert!(link_status.envelopes_received > 0 && link_status.envelopes_queued > 0, "{link_status:?}");
        assert_eq!(link_status.envelopes_dropped_sender_mismatch, 0);
    }
    assert!(devices[1].sync_status().session_clock_aligned, "clock probes ran over the relay");
    assert!(relay.frame_counts.sealed_envelopes > 100, "{:?}", relay.frame_counts);
    assert_eq!(relay.frame_counts.sealed_bodies_looking_unsealed, 0);
}

#[test]
fn clip_sized_bulk_envelope_is_chunked_and_reassembled_both_ways() {
    let (mut relay, _code) = ready_session(&[FIRST_JOINER_NODE_ID]);
    let clip_down = envelope_from(HOST_NODE_ID, FIRST_JOINER_NODE_ID, CLIP_SIZED_ENVELOPE_PAYLOAD_BYTES);
    let control_down = envelope_from(HOST_NODE_ID, u32::MAX, 32);
    relay.link(HOST_NODE_ID).queue_envelope(Some(FIRST_JOINER_NODE_ID), clip_down.clone(), true, 0).unwrap();
    relay.link(HOST_NODE_ID).queue_envelope(None, control_down.clone(), false, 0).unwrap();
    let clip_up = envelope_from(FIRST_JOINER_NODE_ID, HOST_NODE_ID, CLIP_SIZED_ENVELOPE_PAYLOAD_BYTES / 2);
    relay.link(FIRST_JOINER_NODE_ID).queue_envelope(None, clip_up.clone(), true, 0).unwrap();
    relay.pump(STEP_MS);
    // Control overtakes the clip queued before it.
    assert_eq!(received_envelopes(&relay.take_events(FIRST_JOINER_NODE_ID)), vec![control_down, clip_down]);
    assert_eq!(received_envelopes(&relay.take_events(HOST_NODE_ID)), vec![clip_up]);
    let host_status = relay.link(HOST_NODE_ID).status();
    let minimum_chunks = (CLIP_SIZED_ENVELOPE_PAYLOAD_BYTES / default_field_relay_link_tuning().chunk_body_bytes as usize) as u64;
    assert!(host_status.chunks_sent >= minimum_chunks, "{host_status:?}");
    assert_eq!(host_status.frames_rejected_by_relay, 0, "no frame exceeded the relay cap");
}

#[test]
fn a_joiner_hears_only_the_host_even_from_another_key_holder() {
    let (mut relay, _code) = ready_session(&[FIRST_JOINER_NODE_ID, SECOND_JOINER_NODE_ID]);
    // The relay forwards member-to-member frames; the second joiner seals a
    // well-formed envelope straight to the first and one broadcast.
    let direct = envelope_from(SECOND_JOINER_NODE_ID, FIRST_JOINER_NODE_ID, 32);
    let broadcast = envelope_from(SECOND_JOINER_NODE_ID, u32::MAX, 32);
    let second_joiner = relay.link(SECOND_JOINER_NODE_ID);
    second_joiner.queue_envelope(Some(FIRST_JOINER_NODE_ID), direct, false, 0).unwrap();
    second_joiner.queue_envelope(Some(u32::MAX), broadcast.clone(), false, 0).unwrap();
    relay.pump(STEP_MS);
    assert!(received_envelopes(&relay.take_events(FIRST_JOINER_NODE_ID)).is_empty());
    assert_eq!(relay.link(FIRST_JOINER_NODE_ID).status().envelopes_dropped_sender_mismatch, 2);
    assert_eq!(received_envelopes(&relay.take_events(HOST_NODE_ID)), vec![broadcast], "the host still hears every member");
}

#[test]
fn five_wrong_codes_retire_the_code_and_a_reissued_code_works() {
    let mut relay = InMemoryRelay::new(BENCH_RELAY_LIMITS);
    let host = host_link();
    let right_code = host.host_install_join_code(LOOKUP_CODE.into(), CODE_EXPIRES_AT_UNIX_MS).unwrap();
    assert_eq!(right_code.maximum_failed_attempts, 5);
    relay.attach(RelayRole::Host, host);
    let wrong_code = wrong_code_for(&right_code.display_text);
    relay.attach(RelayRole::Node, joiner_link(FIRST_JOINER_NODE_ID, &wrong_code));
    relay.pump(0);
    for attempt in 1..=5_u32 {
        if attempt > 1 {
            let started = relay.link(FIRST_JOINER_NODE_ID).joiner_retry_join_code(wrong_code.clone()).unwrap();
            assert_eq!(started, vec![FieldRelayLinkEvent::JoinCodeExchangeStarted]);
            relay.pump(0);
        }
        let joiner_events = relay.take_events(FIRST_JOINER_NODE_ID);
        assert!(joiner_events.contains(&FieldRelayLinkEvent::JoinCodeRejected { remaining_attempts: None }), "{joiner_events:?}");
        let host_events = relay.take_events(HOST_NODE_ID);
        assert!(
            host_events.contains(&FieldRelayLinkEvent::HostJoinAttemptFailed { failed_attempts: attempt, maximum_failed_attempts: 5 }),
            "attempt {attempt}: {host_events:?}"
        );
        assert_eq!(host_events.contains(&FieldRelayLinkEvent::HostJoinCodeExhausted), attempt == 5, "{host_events:?}");
    }
    assert!(relay.link(HOST_NODE_ID).status().join_code_exhausted);
    // Retired: even the right secret is refused now.
    relay.link(FIRST_JOINER_NODE_ID).joiner_retry_join_code(right_code.display_text.clone()).unwrap();
    relay.pump(0);
    assert!(relay.take_events(FIRST_JOINER_NODE_ID).contains(&FieldRelayLinkEvent::JoinCodeRejected { remaining_attempts: None }));

    let reissued = relay.link(HOST_NODE_ID).host_install_join_code("M3RT".into(), CODE_EXPIRES_AT_UNIX_MS).unwrap();
    assert_eq!(relay.link(HOST_NODE_ID).status().join_code_failed_attempts, 0);
    relay.link(FIRST_JOINER_NODE_ID).joiner_retry_join_code(reissued.display_text).unwrap();
    relay.pump(0);
    let joiner_events = relay.take_events(FIRST_JOINER_NODE_ID);
    assert!(joiner_events.contains(&FieldRelayLinkEvent::JoinCodeAccepted), "{joiner_events:?}");
    assert!(joiner_events.contains(&FieldRelayLinkEvent::LinkReadyChanged { ready: true }));
    assert!(relay.take_events(HOST_NODE_ID).contains(&FieldRelayLinkEvent::HostAdmittedJoinerByCode { peer_id: FIRST_JOINER_NODE_ID }));
    assert!(relay.link(FIRST_JOINER_NODE_ID).joiner_retry_join_code(wrong_code).is_err(), "no retry once keyed");
}

#[test]
fn a_dropped_socket_resumes_with_the_key_and_the_host_can_drop_too() {
    let (mut relay, _code) = ready_session(&[FIRST_JOINER_NODE_ID]);
    relay.disconnect(FIRST_JOINER_NODE_ID, 100);
    let events = relay.take_events(FIRST_JOINER_NODE_ID);
    let reconnect_at_ms = match events.as_slice() {
        [FieldRelayLinkEvent::Disconnected { reconnect_at_ms }, FieldRelayLinkEvent::LinkReadyChanged { ready: false }] => *reconnect_at_ms,
        other => panic!("unexpected events {other:?}"),
    };
    assert!(relay.take_events(HOST_NODE_ID).contains(&FieldRelayLinkEvent::PeerLeft { peer_id: FIRST_JOINER_NODE_ID }));
    let joiner = relay.link(FIRST_JOINER_NODE_ID);
    assert!(!joiner.reconnect_due(reconnect_at_ms - 1) && joiner.reconnect_due(reconnect_at_ms));
    assert!(joiner.connect_parameters().resume_token.is_some());
    relay.connect(FIRST_JOINER_NODE_ID).expect("resume token rebinds the peer id");
    assert_eq!(
        relay.take_events(FIRST_JOINER_NODE_ID),
        vec![
            FieldRelayLinkEvent::Connected { resumed: true, host_present: true, connected_peer_ids: vec![HOST_NODE_ID] },
            FieldRelayLinkEvent::LinkReadyChanged { ready: true }
        ]
    );
    let up = envelope_from(FIRST_JOINER_NODE_ID, HOST_NODE_ID, 64);
    relay.link(FIRST_JOINER_NODE_ID).queue_envelope(Some(HOST_NODE_ID), up.clone(), false, reconnect_at_ms).unwrap();
    relay.pump(reconnect_at_ms);
    assert!(received_envelopes(&relay.take_events(HOST_NODE_ID)).contains(&up));

    relay.disconnect(HOST_NODE_ID, 200);
    assert!(relay.take_events(FIRST_JOINER_NODE_ID).ends_with(&[
        FieldRelayLinkEvent::PeerLeft { peer_id: HOST_NODE_ID },
        FieldRelayLinkEvent::LinkReadyChanged { ready: false },
    ]));
    relay.connect(HOST_NODE_ID).expect("host resumes");
    // The joiner stayed up, so the host hears no PeerJoined for it: the
    // welcome's peer list is how the host keeps counting it.
    assert!(relay.take_events(HOST_NODE_ID).contains(&FieldRelayLinkEvent::Connected {
        resumed: true,
        host_present: true,
        connected_peer_ids: vec![FIRST_JOINER_NODE_ID],
    }));
    assert!(relay.take_events(FIRST_JOINER_NODE_ID).ends_with(&[
        FieldRelayLinkEvent::PeerJoined { peer_id: HOST_NODE_ID },
        FieldRelayLinkEvent::LinkReadyChanged { ready: true },
    ]));
    assert_eq!(relay.link(FIRST_JOINER_NODE_ID).status().authentication_failures, 0);
}

#[test]
fn a_joiner_exchange_lost_to_a_host_drop_restarts_when_the_host_returns() {
    let mut relay = InMemoryRelay::new(BENCH_RELAY_LIMITS);
    let host = host_link();
    let code = host.host_install_join_code(LOOKUP_CODE.into(), CODE_EXPIRES_AT_UNIX_MS).unwrap().display_text;
    relay.attach(RelayRole::Host, host);
    relay.attach(RelayRole::Node, joiner_link(FIRST_JOINER_NODE_ID, &code));
    assert!(relay.take_events(FIRST_JOINER_NODE_ID).contains(&FieldRelayLinkEvent::JoinCodeExchangeStarted));
    // The host's socket dies before the joiner's first flight reaches the
    // relay, which refuses it (no host connected): the attempt is lost.
    relay.disconnect(HOST_NODE_ID, 50);
    relay.pump(50);
    relay.connect(HOST_NODE_ID).expect("host resumes");
    relay.pump(60);
    let joiner_events = relay.take_events(FIRST_JOINER_NODE_ID);
    assert!(joiner_events.contains(&FieldRelayLinkEvent::JoinCodeAccepted), "{joiner_events:?}");
    assert!(joiner_events.contains(&FieldRelayLinkEvent::LinkReadyChanged { ready: true }), "{joiner_events:?}");
    assert_eq!(relay.link(HOST_NODE_ID).status().join_code_failed_attempts, 0, "a restart costs no guess");
}
