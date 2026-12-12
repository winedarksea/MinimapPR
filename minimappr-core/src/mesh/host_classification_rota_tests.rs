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

fn heartbeat(host: &mut FieldHostStateMachine, node_id: NodeId, thermal_headroom_fraction: f32) {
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
    });
    host.on_message(node_id, message, 0);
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
    host.refresh_rotas();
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
