//! Mixed protocol minors are unsupported (postcard cannot bridge two body
//! layouts), so the LAN device refuses them at join: a host answers a
//! joiner on another minor with `KeyExchangeFlight::Rejected` and never
//! admits it; a joiner that hears a host on another minor raises one
//! `PeerRunsDifferentAppBuild` notice instead of failing to decode frames.

mod support;

use minimappr_core::protocol::session_messages::{JoinCodeKeyExchange, JoinRequest, NodeDescriptor};
use minimappr_core::protocol::wire_codes::{KeyExchangeFlight, NodeKind, SessionRole};
use minimappr_core::protocol::{
    decode_field_message_frame, DecodedFrame, FieldMessage, SessionId, FIELD_PROTOCOL_MAJOR_VERSION, FIELD_PROTOCOL_MINOR_VERSION,
};
use minimappr_ffi::lan_envelope::{LanEnvelope, LanPayload, LAN_PROTOCOL_VERSION};
use minimappr_ffi::mesh_device::{FieldDeviceAction, FieldDeviceNotice, FieldMeshDevice};
use minimappr_ffi::sync_status::FieldDeviceRole;
use support::two_phone_session::{setup, tuning, HOST_NODE_ID, JOINER_NODE_ID, SECOND_NS, SESSION_ID};

const OTHER_BUILD_MINOR: u16 = FIELD_PROTOCOL_MINOR_VERSION - 1;

/// `message` as a peer on `minor` would frame it. Postcard writes each
/// header u16 below 128 as one byte, so the minor is byte 1.
fn frame_on_minor(message: &FieldMessage, minor: u16) -> Vec<u8> {
    let mut frame = message.encode_frame().expect("encodes");
    let expected_header = [FIELD_PROTOCOL_MAJOR_VERSION as u8, FIELD_PROTOCOL_MINOR_VERSION as u8, message.message_kind_id() as u8];
    assert_eq!(frame[..3], expected_header, "single-byte varint header");
    frame[1] = u8::try_from(minor).expect("small minor");
    frame
}

fn envelope(sender: u32, recipient: u32, sequence: u64, payload: LanPayload) -> Vec<u8> {
    LanEnvelope { sender_node_id: sender, recipient_node_id: recipient, sender_sequence: sequence, payload }.encode()
}

fn hello(sender: u32, recipient: u32, can_host: bool) -> Vec<u8> {
    let payload = LanPayload::Hello { session_id: SESSION_ID, node_id: sender, protocol_version: LAN_PROTOCOL_VERSION, can_host };
    envelope(sender, recipient, 1, payload)
}

fn join_request() -> FieldMessage {
    FieldMessage::JoinRequest(JoinRequest {
        session_id: SessionId(SESSION_ID),
        join_token: [0; 16],
        requested_role: SessionRole::Joiner,
        node_descriptor: NodeDescriptor {
            node_kind: NodeKind::Phone,
            platform_name: "synthetic".into(),
            app_version: "older".into(),
            capture_sample_rate_hz: 48_000,
            microphone_count: 1,
            microphone_positions_body_frame_m: Vec::new(),
            can_classify: false,
            can_host: false,
            can_emit_chirps: true,
            has_pps_clock: false,
        },
        display_name: None,
        available_classifier_model_ids: vec![3],
    })
}

fn device(node_id: u32, role: FieldDeviceRole, session_id: [u8; 16]) -> FieldMeshDevice {
    let device = FieldMeshDevice::new(setup(node_id, role, session_id, false), tuning(), 0, None).expect("device");
    device.set_transport_link_up(0, true);
    device
}

fn notice_count(actions: &[FieldDeviceAction], wanted: FieldDeviceNotice) -> usize {
    actions.iter().filter(|action| matches!(action, FieldDeviceAction::UserNotice { notice } if *notice == wanted)).count()
}

#[test]
fn host_refuses_a_joiner_on_another_protocol_minor() {
    let host = device(HOST_NODE_ID, FieldDeviceRole::Host, SESSION_ID);
    host.receive_envelope(SECOND_NS, hello(JOINER_NODE_ID, HOST_NODE_ID, false)).expect("hello");
    let join = envelope(JOINER_NODE_ID, HOST_NODE_ID, 2, LanPayload::FieldFrame(frame_on_minor(&join_request(), OTHER_BUILD_MINOR)));
    let actions = host.receive_envelope(2 * SECOND_NS, join.clone()).expect("refused, not a decode error");

    assert_eq!(notice_count(&actions, FieldDeviceNotice::PeerRunsDifferentAppBuild), 1);
    let refusals: Vec<FieldMessage> = actions
        .iter()
        .filter_map(|action| match action {
            FieldDeviceAction::SendEnvelope { recipient_node_id: Some(JOINER_NODE_ID), envelope, .. } => Some(envelope),
            _ => None,
        })
        .filter_map(|bytes| match LanEnvelope::decode(bytes).expect("envelope").payload {
            LanPayload::FieldFrame(frame) => Some(frame),
            _ => None,
        })
        .map(|frame| match decode_field_message_frame(&frame).expect("this build's frame") {
            DecodedFrame::Known { minor_version, message } => {
                assert_eq!(minor_version, FIELD_PROTOCOL_MINOR_VERSION, "the refusal's header shows the host's minor");
                message
            }
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(
        refusals,
        vec![FieldMessage::JoinCodeKeyExchange(JoinCodeKeyExchange {
            session_id: SessionId(SESSION_ID),
            joiner_attempt_id: 0,
            flight: KeyExchangeFlight::Rejected,
            payload: Vec::new(),
        })]
    );

    let retry = host.receive_envelope(3 * SECOND_NS, join).expect("refused again");
    assert_eq!(notice_count(&retry, FieldDeviceNotice::PeerRunsDifferentAppBuild), 0, "one notice per peer");
    let picture = host.session_picture(3 * SECOND_NS);
    assert!(picture.nodes.iter().all(|node| node.node_id != JOINER_NODE_ID), "never admitted: {:?}", picture.nodes);
}

#[test]
fn joiner_notices_a_host_on_another_protocol_minor_once() {
    let joiner = device(JOINER_NODE_ID, FieldDeviceRole::Joiner, [0; 16]);
    joiner.receive_envelope(SECOND_NS, hello(HOST_NODE_ID, JOINER_NODE_ID, true)).expect("hello");
    let refusal = FieldMessage::JoinCodeKeyExchange(JoinCodeKeyExchange {
        session_id: SessionId(SESSION_ID),
        joiner_attempt_id: 0,
        flight: KeyExchangeFlight::Rejected,
        payload: Vec::new(),
    });
    let from_host = |sequence| envelope(HOST_NODE_ID, JOINER_NODE_ID, sequence, LanPayload::FieldFrame(frame_on_minor(&refusal, OTHER_BUILD_MINOR)));
    let first = joiner.receive_envelope(2 * SECOND_NS, from_host(2)).expect("dropped, not a decode error");
    assert_eq!(notice_count(&first, FieldDeviceNotice::PeerRunsDifferentAppBuild), 1);
    let second = joiner.receive_envelope(3 * SECOND_NS, from_host(3)).expect("dropped");
    assert_eq!(notice_count(&second, FieldDeviceNotice::PeerRunsDifferentAppBuild), 0);
    assert!(!joiner.sync_status().joined);
}
