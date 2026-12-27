//! A long session log must not keep capture from the device.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use minimappr_core::mesh::regionally_uncertain_labels::RegionallyUncertainLabels;
use minimappr_core::protocol::mesh_messages::{EventLogAppend, EventLogEntry};
use minimappr_core::protocol::NodeId;

use super::tests::{detection, membership};
use crate::mesh_device::{FieldDeviceSetup, FieldMeshDevice};
use crate::mesh_tuning::default_field_mesh_tuning;
use crate::sync_status::FieldDeviceRole;
use crate::reportable_sound_category_ffi::FieldReportableSoundCategory;

const SECOND_NS: i64 = 1_000_000_000;
const CALLS: u64 = 10_000;
const BLOCK_SAMPLES: usize = 960;

fn host_with_a_long_log() -> FieldMeshDevice {
    let setup = FieldDeviceSetup {
        node_id: 7,
        session_id: vec![0x5A; 16],
        role: FieldDeviceRole::Host,
        platform_name: "synthetic".into(),
        app_version: "test".into(),
        can_classify: false,
        can_emit_chirps: true,
        reportable_sound_categories: vec![FieldReportableSoundCategory::Birds],
        rolling_buffer_seconds: 20,
        display_name: None,
        transport: None,
        available_classifier_model_ids: vec![3],
    };
    let device = FieldMeshDevice::new(setup, default_field_mesh_tuning(), SECOND_NS, None).expect("device");
    {
        let mut state = device.lock();
        let mirror = &mut state.node.as_mut().expect("a host has a node").mirror;
        let term = mirror.entries().last().map_or(1, |entry| entry.host_term);
        let head = mirror.head_sequence();
        let messages = (1..=CALLS).flat_map(|id| [detection(NodeId(7), id, 811, 0.8), membership(id, NodeId(7), id, id as i64, 811, false)]);
        let entries: Vec<EventLogEntry> = messages
            .zip(head + 1..)
            .map(|(message, sequence)| EventLogEntry { sequence, host_term: term, field_message_frame: message.encode_frame().expect("frame") })
            .collect();
        let host_head_sequence = head + entries.len() as u64;
        mirror.apply(&EventLogAppend { host_node_id: NodeId(7), host_term: term, host_head_sequence, entries });
    }
    device
}

/// Counts the blocks that got through while the picture was made, not how
/// long one waited: a busy test machine delays both alike.
#[test]
fn capture_goes_on_while_a_long_log_is_folded_again() {
    let device = host_with_a_long_log();
    device.session_picture(2 * SECOND_NS);
    device.lock().picture.set_regionally_uncertain_labels(RegionallyUncertainLabels::new([812], 0.7, None));
    let (folding, done, blocks) = (AtomicBool::new(false), AtomicBool::new(false), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut first_sample = 0u64;
            while !done.load(Ordering::SeqCst) {
                device.push_capture_block(first_sample, vec![0; BLOCK_SAMPLES * 2]).expect("block");
                first_sample += BLOCK_SAMPLES as u64;
                blocks.fetch_add(usize::from(folding.load(Ordering::SeqCst)), Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        std::thread::sleep(Duration::from_millis(50));
        folding.store(true, Ordering::SeqCst);
        let picture = device.session_picture(3 * SECOND_NS);
        folding.store(false, Ordering::SeqCst);
        done.store(true, Ordering::SeqCst);
        assert_eq!(picture.calls.last().map(|call| call.call_id), Some(CALLS), "the whole log is in the picture");
    });
    let through = blocks.load(Ordering::SeqCst);
    assert!(through >= 8, "only {through} blocks got through");
}
