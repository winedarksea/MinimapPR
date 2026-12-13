//! Joiner re-Hello after a link drop, and the relay session cap reaching
//! the host's transport policy.

use minimappr_core::protocol::wire_codes::SessionTransportCode;

use crate::lan_envelope::{LanEnvelope, LanPayload};
use crate::mesh_device::{FieldDeviceAction, FieldDeviceNotice, FieldDeviceSetup, FieldMeshDevice, FieldSessionTransport};
use crate::mesh_tuning::default_field_mesh_tuning;
use crate::reportable_sound_category_ffi::FieldReportableSoundCategory;
use crate::sync_status::FieldDeviceRole;

const SESSION_ID: [u8; 16] = [0x5A; 16];
const HOST_NODE_ID: u32 = 0x1000_0001;
const JOINER_NODE_ID: u32 = 0x2000_0002;
const STEP_NS: i64 = 50_000_000;
const STEPS_TO_ALIGN: usize = 100;

fn device(node_id: u32, role: FieldDeviceRole, transport: FieldSessionTransport) -> FieldMeshDevice {
    let session_id = if role == FieldDeviceRole::Host { SESSION_ID.to_vec() } else { vec![0; 16] };
    let setup = FieldDeviceSetup {
        node_id,
        session_id,
        role,
        platform_name: "synthetic".into(),
        app_version: "test".into(),
        can_classify: false,
        can_emit_chirps: false,
        reportable_sound_categories: vec![FieldReportableSoundCategory::Birds],
        rolling_buffer_seconds: 20,
        display_name: None,
        transport: Some(transport),
        available_classifier_model_ids: Vec::new(),
    };
    FieldMeshDevice::new(setup, default_field_mesh_tuning(), 0, None).expect("device")
}

fn sent_payloads(actions: &[FieldDeviceAction]) -> Vec<(Option<u32>, LanPayload)> {
    actions
        .iter()
        .filter_map(|action| match action {
            FieldDeviceAction::SendEnvelope { recipient_node_id, envelope, .. } => {
                Some((*recipient_node_id, LanEnvelope::decode(envelope).expect("own envelope decodes").payload))
            }
            _ => None,
        })
        .collect()
}

fn sends_hello(actions: &[FieldDeviceAction]) -> bool {
    sent_payloads(actions).iter().any(|(_, payload)| matches!(payload, LanPayload::Hello { .. }))
}

/// A lossless star: every envelope either side sends reaches the other.
fn deliver(to: &FieldMeshDevice, now_ns: i64, actions: Vec<FieldDeviceAction>) -> Vec<FieldDeviceAction> {
    let mut replies = Vec::new();
    for action in actions {
        if let FieldDeviceAction::SendEnvelope { envelope, .. } = action {
            replies.extend(to.receive_envelope(now_ns, envelope).expect("peer envelope"));
        }
    }
    replies
}

fn step_pair(host: &FieldMeshDevice, joiner: &FieldMeshDevice, now_ns: i64) {
    let mut joiner_out = joiner.tick(now_ns);
    let mut host_out = host.tick(now_ns);
    while !joiner_out.is_empty() || !host_out.is_empty() {
        let to_joiner = deliver(joiner, now_ns, std::mem::take(&mut host_out));
        let to_host = deliver(host, now_ns, std::mem::take(&mut joiner_out));
        joiner_out = to_joiner;
        host_out = to_host;
    }
}

#[test]
fn a_joiner_says_hello_again_after_its_link_drops_and_returns() {
    let host = device(HOST_NODE_ID, FieldDeviceRole::Host, FieldSessionTransport::LocalNetwork);
    let joiner = device(JOINER_NODE_ID, FieldDeviceRole::Joiner, FieldSessionTransport::LocalNetwork);
    joiner.set_transport_link_up(0, true);
    let mut now_ns = 0;
    for _ in 0..STEPS_TO_ALIGN {
        now_ns += STEP_NS;
        step_pair(&host, &joiner, now_ns);
    }
    let before = joiner.sync_status();
    assert_eq!(before.host_node_id, Some(HOST_NODE_ID));
    assert!(before.clock_probe_exchanges_accepted > 0, "{before:?}");

    now_ns += STEP_NS;
    joiner.set_transport_link_up(now_ns, false);
    assert!(joiner.tick(now_ns).iter().all(|action| !matches!(action, FieldDeviceAction::SendEnvelope { .. })), "no sends while down");
    joiner.set_transport_link_up(now_ns, true);
    let first_tick_after_link_up = joiner.tick(now_ns);
    assert!(sends_hello(&first_tick_after_link_up), "a known host still gets a fresh Hello: {first_tick_after_link_up:?}");

    // The host answers with a unicast Hello; the joiner then probes again.
    let host_answer = deliver(&host, now_ns, first_tick_after_link_up);
    assert!(sent_payloads(&host_answer).iter().any(|(recipient, payload)| *recipient == Some(JOINER_NODE_ID) && matches!(payload, LanPayload::Hello { .. })));
    let _ = deliver(&joiner, now_ns, host_answer);
    let exchanges_before_rebind = joiner.sync_status().clock_probe_exchanges_accepted;
    for _ in 0..STEPS_TO_ALIGN {
        now_ns += STEP_NS;
        step_pair(&host, &joiner, now_ns);
    }
    assert!(!sends_hello(&joiner.tick(now_ns)), "Hello stops once answered");
    assert!(joiner.sync_status().clock_probe_exchanges_accepted > exchanges_before_rebind);
}

fn without_hellos(actions: Vec<FieldDeviceAction>) -> Vec<FieldDeviceAction> {
    actions
        .into_iter()
        .filter(|action| match action {
            FieldDeviceAction::SendEnvelope { envelope, .. } => !matches!(LanEnvelope::decode(envelope).expect("decodes").payload, LanPayload::Hello { .. }),
            _ => true,
        })
        .collect()
}

#[test]
fn an_unanswered_hello_backs_off_while_clock_probes_keep_flowing() {
    let host = device(HOST_NODE_ID, FieldDeviceRole::Host, FieldSessionTransport::LocalNetwork);
    let joiner = device(JOINER_NODE_ID, FieldDeviceRole::Joiner, FieldSessionTransport::LocalNetwork);
    joiner.set_transport_link_up(0, true);
    let mut now_ns = 0;
    for _ in 0..STEPS_TO_ALIGN {
        now_ns += STEP_NS;
        step_pair(&host, &joiner, now_ns);
    }
    now_ns += STEP_NS;
    joiner.set_transport_link_up(now_ns, false);
    joiner.set_transport_link_up(now_ns, true);
    let exchanges_before = joiner.sync_status().clock_probe_exchanges_accepted;

    // A host that never answers this Hello (it restarted under another session).
    const SIMULATED_SECONDS: i64 = 120;
    let steps = SIMULATED_SECONDS * 1_000_000_000 / STEP_NS;
    let mut hellos_sent = 0;
    for _ in 0..steps {
        now_ns += STEP_NS;
        let joiner_out = joiner.tick(now_ns);
        hellos_sent += sent_payloads(&joiner_out).iter().filter(|(_, payload)| matches!(payload, LanPayload::Hello { .. })).count();
        let echoes = deliver(&host, now_ns, without_hellos(joiner_out));
        deliver(&joiner, now_ns, echoes);
        let _ = host.tick(now_ns);
    }
    // 5 at 1 s, then 2, 4, 8, 16, 32, 60 s...: about 10 in two minutes, not 120.
    assert!(hellos_sent <= 12, "Hello backs off: {hellos_sent} in {SIMULATED_SECONDS} s");
    assert!(hellos_sent >= 6, "Hello keeps retrying: {hellos_sent}");
    assert!(joiner.sync_status().clock_probe_exchanges_accepted > exchanges_before, "probes keep the clock alive");
}

#[test]
fn the_hello_retry_schedule_doubles_to_its_cap() {
    let schedule = super::JoinerHelloRetrySchedule::DEFAULT;
    let base = schedule.base_interval_ns;
    assert_eq!(schedule.interval_after(0), base);
    assert_eq!(schedule.interval_after(schedule.attempts_at_base_interval - 1), base);
    assert_eq!(schedule.interval_after(schedule.attempts_at_base_interval), 2 * base);
    assert_eq!(schedule.interval_after(schedule.attempts_at_base_interval + 1), 4 * base);
    assert_eq!(schedule.interval_after(u32::MAX), schedule.maximum_interval_ns);
}

#[test]
fn a_relay_session_cap_moves_a_relay_host_off_the_relay_once() {
    let host = device(HOST_NODE_ID, FieldDeviceRole::Host, FieldSessionTransport::CloudRelay);
    assert_eq!(host.lock().host.as_ref().expect("host").transport.active(), SessionTransportCode::CloudRelay);
    let actions = host.report_relay_session_cap_reached(STEP_NS);
    assert!(
        actions.iter().any(|action| matches!(action, FieldDeviceAction::UserNotice { notice: FieldDeviceNotice::SessionTransportSwitched })),
        "{actions:?}"
    );
    assert!(sent_payloads(&actions).iter().any(|(recipient, _)| recipient.is_none()), "the switch is announced to every phone");
    // Online-only preference: no hotspot to move to, so detection-only.
    assert_eq!(host.lock().host.as_ref().expect("host").transport.active(), SessionTransportCode::SoloDetectionOnly);
    assert!(host.report_relay_session_cap_reached(2 * STEP_NS).is_empty(), "a second refusal changes nothing");
}

#[test]
fn a_relay_session_cap_leaves_a_lan_host_and_a_joiner_alone() {
    let lan_host = device(HOST_NODE_ID, FieldDeviceRole::Host, FieldSessionTransport::LocalNetwork);
    assert!(lan_host.report_relay_session_cap_reached(STEP_NS).is_empty());
    assert_eq!(lan_host.lock().host.as_ref().expect("host").transport.active(), SessionTransportCode::LocalHotspot);
    let joiner = device(JOINER_NODE_ID, FieldDeviceRole::Joiner, FieldSessionTransport::CloudRelay);
    assert!(joiner.report_relay_session_cap_reached(STEP_NS).is_empty());
}

#[test]
fn a_repeated_link_up_is_not_a_new_link_and_sends_no_extra_hello() {
    let joiner = device(JOINER_NODE_ID, FieldDeviceRole::Joiner, FieldSessionTransport::LocalNetwork);
    joiner.set_transport_link_up(0, true);
    assert!(sends_hello(&joiner.tick(STEP_NS)), "the first link-up says Hello");
    // The shell reports link-up again (no drop in between): no fresh Hello.
    joiner.set_transport_link_up(2 * STEP_NS, true);
    assert!(!sends_hello(&joiner.tick(2 * STEP_NS)), "a repeated link-up keeps the Hello backoff");
    // A real drop and return re-arms it.
    joiner.set_transport_link_up(3 * STEP_NS, false);
    joiner.set_transport_link_up(3 * STEP_NS, true);
    assert!(sends_hello(&joiner.tick(3 * STEP_NS)), "down then up says Hello again");
}
