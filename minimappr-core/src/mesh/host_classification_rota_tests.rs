//! Host dealing: no rota while every phone is cool, a rota per model while a
//! clump member is warm (with hysteresis), and a clump where one phone
//! lacks a selected model still covering every model on every window.

use std::collections::{BTreeMap, BTreeSet};

use crate::layout::filtered_map_anchor::FilteredMapAnchor;
use crate::layout::gps_anchor_fit::ChiralityCue;
use crate::mesh::classification_rota::{classification_duty, off_duty_classifier_model_ids, runnable_duty_model_ids};
use crate::mesh::clock_mapping::NodeClockMapping;
use crate::mesh::config::MeshConfig;
use crate::mesh::host_state_machine::FieldHostStateMachine;
use crate::mesh::host_transport_policy::{CellLinkQuality, SessionTransportPreference};
use crate::mesh::island_sync_engine::{IslandLayout, IslandState};
use crate::mesh::node_split_brain_tests::phone;
use crate::mesh::session_settings_application::HostSessionOpening;
use crate::protocol::mesh_messages::{ClassificationClump, ClassificationRota};
use crate::protocol::session_messages::Heartbeat;
use crate::protocol::session_settings_messages::SessionClassifierMember;
use crate::protocol::wire_codes::{MotionState, PhonePlacement};
use crate::protocol::{FieldMessage, NodeId};

use super::super::event_log::decode_entry;

const ISLAND_ID: u32 = 1;
const BIRDNET: u16 = 3;
const YAMNET: u16 = 4;
const DRONE_HEAD: u16 = 5;
const ALL_MODELS: [u16; 3] = [BIRDNET, YAMNET, DRONE_HEAD];
const HOST: NodeId = NodeId(1);
const FULL_PHONE: NodeId = NodeId(2);
const BIRDNET_ONLY_PHONE: NodeId = NodeId(3);
const COOL_HEADROOM: f32 = 0.95;

fn member(classifier_model_id: u16) -> SessionClassifierMember {
    SessionClassifierMember { classifier_model_id, min_confidence: 0.3, min_frame_fraction: None, ambient_margin: None, min_mean_confidence: None, min_winning_frame_count: None }
}

/// Host + two joiners within a metre of each other, all on one island.
fn host_with_clump(joiner_models: &[(NodeId, Vec<u16>)]) -> FieldHostStateMachine {
    let config = MeshConfig::default();
    let mut opening = HostSessionOpening::for_mesh_config(HOST, phone(), &config).unwrap();
    opening.host_available_classifier_model_ids = ALL_MODELS.to_vec();
    opening.session_settings.classifier_members = ALL_MODELS.iter().map(|model| member(*model)).collect();
    let (mut host, _) =
        FieldHostStateMachine::new_session(opening, config.clone(), SessionTransportPreference::LocalOnly, CellLinkQuality::NoSignal, 0).unwrap();
    for (node, models) in joiner_models {
        host.membership.admit(*node, phone(), None, models.clone(), 0.0);
    }
    for node in std::iter::once(HOST).chain(joiner_models.iter().map(|(node, _)| *node)) {
        host.membership.note_heard(node, 0);
    }
    let members: BTreeSet<NodeId> = std::iter::once(HOST).chain(joiner_models.iter().map(|(node, _)| *node)).collect();
    let local_positions_m: BTreeMap<NodeId, [f64; 3]> =
        members.iter().enumerate().map(|(index, node)| (*node, [index as f64 * 0.8, 0.0, 1.4])).collect();
    let layout = IslandLayout {
        captured_ms: 0,
        sigmas_m: members.iter().map(|node| (*node, 0.05)).collect(),
        local_positions_m,
        anchor: None,
    };
    host.sync.engine.islands.insert(ISLAND_ID, IslandState {
        island_id: ISLAND_ID,
        tracker_epoch: 1,
        members,
        reference_node: Some(HOST),
        filters: BTreeMap::new(),
        last_reference_time_s: 0.0,
        layout: Some(layout),
        previous_layout: None,
        layout_epoch: 1,
        chirality_cue: ChiralityCue::Unknown,
        anchor: None,
        anchor_tracker: FilteredMapAnchor::new(config.island_sync.anchor_tracking.clone()),
        anchor_generation: 0,
        group_is_still: true,
    });
    host
}

/// A heartbeat at `now_ms` re-sending the member's current model list.
fn heartbeat_at(host: &mut FieldHostStateMachine, node_id: NodeId, thermal_headroom_fraction: f32, now_ms: u64) {
    let models = host.membership.members[&node_id].available_classifier_model_ids.clone();
    heartbeat_with_models(host, node_id, thermal_headroom_fraction, models, now_ms);
}

fn heartbeat(host: &mut FieldHostStateMachine, node_id: NodeId, thermal_headroom_fraction: f32) {
    heartbeat_at(host, node_id, thermal_headroom_fraction, 0);
}

fn heartbeat_with_models(host: &mut FieldHostStateMachine, node_id: NodeId, thermal_headroom_fraction: f32, models: Vec<u16>, now_ms: u64) {
    let message = FieldMessage::Heartbeat(Heartbeat {
        node_id,
        local_sequence: 0,
        device_sample_index_now: 0,
        thermal_headroom_fraction,
        battery_fraction: 1.0,
        placement: PhonePlacement::Handheld,
        motion_state: MotionState::Still,
        mic_only_mode: false,
        capture_overrun_count: 0,
        gnss_fix: None,
        available_classifier_model_ids: models,
    });
    host.on_message(node_id, message, now_ms);
}

fn logged_rotas(host: &FieldHostStateMachine) -> Vec<ClassificationRota> {
    host.event_log
        .entries()
        .iter()
        .filter_map(|entry| match decode_entry(entry) {
            Some(FieldMessage::ClassificationRota(rota)) => Some(rota),
            _ => None,
        })
        .collect()
}

#[test]
fn no_rota_is_published_while_every_phone_is_cool() {
    let mut host = host_with_clump(&[(FULL_PHONE, ALL_MODELS.to_vec()), (BIRDNET_ONLY_PHONE, vec![BIRDNET])]);
    for node in [HOST, FULL_PHONE, BIRDNET_ONLY_PHONE] {
        heartbeat(&mut host, node, COOL_HEADROOM);
    }
    host.refresh_rotas(0);
    assert!(logged_rotas(&host).is_empty());
    assert!(host.rota.published_rota(ISLAND_ID).is_none());
}

#[test]
fn a_warm_member_deals_a_rota_per_model_and_cooling_withdraws_it() {
    let rota_config = MeshConfig::default().rota;
    let mut host = host_with_clump(&[(FULL_PHONE, ALL_MODELS.to_vec()), (BIRDNET_ONLY_PHONE, vec![BIRDNET])]);
    heartbeat(&mut host, FULL_PHONE, rota_config.deal_below_thermal_headroom - 0.05);
    let dealt = host.rota.published_rota(ISLAND_ID).expect("a warm member deals a rota").clone();
    assert_eq!(
        dealt.clumps,
        vec![
            ClassificationClump { classifier_model_id: BIRDNET, member_node_ids: vec![HOST, FULL_PHONE, BIRDNET_ONLY_PHONE] },
            // The BirdNET-only phone cannot share YAMNet (and the drone head on it).
            ClassificationClump { classifier_model_id: YAMNET, member_node_ids: vec![HOST, FULL_PHONE] },
        ]
    );
    // Inside the hysteresis band: unchanged, nothing new logged.
    let in_band = (rota_config.deal_below_thermal_headroom + rota_config.withdraw_at_or_above_thermal_headroom) / 2.0;
    heartbeat(&mut host, FULL_PHONE, in_band);
    assert_eq!(logged_rotas(&host).len(), 1);
    heartbeat(&mut host, FULL_PHONE, rota_config.withdraw_at_or_above_thermal_headroom);
    let rotas = logged_rotas(&host);
    assert_eq!(rotas.len(), 2);
    assert!(rotas[1].clumps.is_empty(), "cooling publishes an empty rota so members take full duty back");
}

#[test]
fn a_phone_missing_the_drone_head_does_not_share_yamnet_duty() {
    let rota_config = MeshConfig::default().rota;
    let mut host = host_with_clump(&[(FULL_PHONE, ALL_MODELS.to_vec()), (BIRDNET_ONLY_PHONE, vec![BIRDNET, YAMNET])]);
    heartbeat(&mut host, HOST, rota_config.deal_below_thermal_headroom - 0.05);
    let rota = host.rota.published_rota(ISLAND_ID).unwrap();
    let yamnet = rota.clumps.iter().find(|clump| clump.classifier_model_id == YAMNET).unwrap();
    assert_eq!(yamnet.member_node_ids, vec![HOST, FULL_PHONE]);
}

#[test]
fn every_selected_model_runs_on_every_window_when_one_phone_lacks_a_model() {
    let rota_config = MeshConfig::default().rota;
    let joiners = [(FULL_PHONE, ALL_MODELS.to_vec()), (BIRDNET_ONLY_PHONE, vec![BIRDNET])];
    let mut host = host_with_clump(&joiners);
    heartbeat(&mut host, BIRDNET_ONLY_PHONE, rota_config.deal_below_thermal_headroom - 0.05);
    let rota = host.rota.published_rota(ISLAND_ID).unwrap().clone();
    let settings = host.session_settings.clone().unwrap();
    let phones: Vec<(NodeId, Vec<u16>)> = std::iter::once((HOST, ALL_MODELS.to_vec())).chain(joiners).collect();
    let clock = NodeClockMapping::identity(0, 0.0);
    // Every 10 ms over 6 s: slot interiors and every boundary.
    for step in 0..600 {
        let window_start_s = step as f64 * 0.01;
        let mut models_run: BTreeSet<u16> = BTreeSet::new();
        for (node, available) in &phones {
            let off_duty = off_duty_classifier_model_ids(Some(&rota), *node, Some(&clock), window_start_s);
            let runnable = runnable_duty_model_ids(Some(&settings), available);
            let duty = classification_duty(false, &runnable, off_duty.clone());
            if duty.on_duty {
                models_run.extend(available.iter().filter(|model| !off_duty.contains(model)));
            }
        }
        assert_eq!(models_run, ALL_MODELS.into_iter().collect(), "window at {window_start_s:.2} s");
    }
}

fn warm_headroom() -> f32 {
    MeshConfig::default().rota.deal_below_thermal_headroom - 0.05
}

#[test]
fn a_runtime_load_failure_reaches_the_host_by_heartbeat_and_re_deals_that_model() {
    let mut host = host_with_clump(&[(FULL_PHONE, ALL_MODELS.to_vec()), (BIRDNET_ONLY_PHONE, vec![BIRDNET])]);
    heartbeat(&mut host, HOST, warm_headroom());
    let yamnet_members = |host: &FieldHostStateMachine| {
        let rota = host.rota.published_rota(ISLAND_ID).unwrap();
        rota.clumps.iter().find(|clump| clump.classifier_model_id == YAMNET).map(|clump| clump.member_node_ids.clone())
    };
    assert_eq!(yamnet_members(&host), Some(vec![HOST, FULL_PHONE]));
    // FULL_PHONE's YAMNet failed to load: its heartbeat now lists BirdNET and the drone head only.
    heartbeat_with_models(&mut host, FULL_PHONE, COOL_HEADROOM, vec![BIRDNET, DRONE_HEAD], 0);
    assert_eq!(yamnet_members(&host), None, "the host alone runs YAMNet again, on every window");
    let birdnet = host.rota.published_rota(ISLAND_ID).unwrap().clumps.iter().find(|clump| clump.classifier_model_id == BIRDNET).cloned();
    assert_eq!(birdnet.unwrap().member_node_ids, vec![HOST, FULL_PHONE, BIRDNET_ONLY_PHONE]);
}

#[test]
fn a_silent_member_loses_its_slots_and_a_silent_warm_member_withdraws_the_rota() {
    let timeout_ms = MeshConfig::default().liveness.node_presence_timeout_ms;
    let mut host = host_with_clump(&[(FULL_PHONE, ALL_MODELS.to_vec()), (BIRDNET_ONLY_PHONE, vec![BIRDNET])]);
    heartbeat(&mut host, HOST, warm_headroom());
    let later_ms = timeout_ms + 1;
    // BIRDNET_ONLY_PHONE went silent; the other two keep talking.
    heartbeat_at(&mut host, FULL_PHONE, COOL_HEADROOM, later_ms);
    heartbeat_at(&mut host, HOST, warm_headroom(), later_ms);
    let birdnet = host.rota.published_rota(ISLAND_ID).unwrap().clumps[0].clone();
    assert_eq!(birdnet.member_node_ids, vec![HOST, FULL_PHONE], "the silent phone's slots pass to its partners");
    // Now the warm host itself is the one heard last; FULL_PHONE alone is present.
    let much_later_ms = later_ms + timeout_ms + 1;
    host.membership.note_heard(FULL_PHONE, much_later_ms);
    host.refresh_rotas(much_later_ms);
    assert!(host.rota.warm_node_ids().is_empty(), "a gone member's warm flag is dropped");
    assert!(host.rota.published_rota(ISLAND_ID).unwrap().clumps.is_empty());
}

#[test]
fn a_rota_for_an_island_that_vanished_is_withdrawn() {
    const MERGED_ISLAND_ID: u32 = 7;
    let mut host = host_with_clump(&[(FULL_PHONE, ALL_MODELS.to_vec()), (BIRDNET_ONLY_PHONE, vec![BIRDNET])]);
    heartbeat(&mut host, HOST, warm_headroom());
    assert!(!host.rota.published_rota(ISLAND_ID).unwrap().clumps.is_empty());
    let mut island = host.sync.engine.islands.remove(&ISLAND_ID).unwrap();
    island.island_id = MERGED_ISLAND_ID;
    host.sync.engine.islands.insert(MERGED_ISLAND_ID, island);
    host.refresh_rotas(0);
    let rotas = logged_rotas(&host);
    let withdrawal = rotas.iter().find(|rota| rota.island_id == ISLAND_ID && rota.clumps.is_empty());
    assert!(withdrawal.is_some(), "the vanished island's rota is withdrawn");
    assert!(host.rota.published_rota(ISLAND_ID).is_none());
    assert!(!host.rota.published_rota(MERGED_ISLAND_ID).unwrap().clumps.is_empty());
    // Logged once: a later refresh does not withdraw it again.
    host.refresh_rotas(0);
    assert_eq!(logged_rotas(&host).len(), rotas.len());
}

#[test]
fn a_member_with_unknown_headroom_is_not_warm() {
    const UNKNOWN_HEADROOM: f32 = -1.0;
    let mut host = host_with_clump(&[(FULL_PHONE, ALL_MODELS.to_vec())]);
    heartbeat(&mut host, FULL_PHONE, UNKNOWN_HEADROOM);
    assert!(host.rota.warm_node_ids().is_empty());
    assert!(host.rota.published_rota(ISLAND_ID).is_none());
}

#[test]
fn a_mic_only_latch_drops_the_member_from_its_clumps_at_once() {
    let mut host = host_with_clump(&[(FULL_PHONE, ALL_MODELS.to_vec()), (BIRDNET_ONLY_PHONE, vec![BIRDNET])]);
    heartbeat(&mut host, HOST, warm_headroom());
    let message = FieldMessage::NodeStatusChange(crate::protocol::mesh_messages::NodeStatusChange {
        node_id: BIRDNET_ONLY_PHONE,
        local_sequence: 1,
        change: crate::protocol::wire_codes::NodeStatusChangeCode::ThermalMicOnly,
        device_sample_index: 0,
    });
    host.on_message(BIRDNET_ONLY_PHONE, message, 0);
    let birdnet = host.rota.published_rota(ISLAND_ID).unwrap().clumps[0].clone();
    assert_eq!(birdnet.member_node_ids, vec![HOST, FULL_PHONE]);
}
