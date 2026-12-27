//! What the host logs about an entity's position when a call could not be
//! located, and when only maintenance moved it: phones tell from these
//! updates which call a position belongs to.

use std::collections::BTreeMap;

use super::call_pipeline::{CallFix, LocalizedCallRecord, LocalizedCluster};
use super::config::{EntityContourConfig, EntityTrackingConfig, FixCovarianceCalibrationConfig};
use super::host_entity_tracking::{EntityUpdateContext, HostEntityTracking};
use crate::protocol::detection_messages::BirdEntityUpdate;
use crate::protocol::wire_codes::SpeciesScore;
use crate::protocol::NodeId;

struct Host {
    tracking: HostEntityTracking,
    next_bird_entity_id: u64,
}

impl Host {
    fn new() -> Self {
        Self { tracking: HostEntityTracking::default(), next_bird_entity_id: 0 }
    }

    fn with_context<T>(&mut self, run: impl FnOnce(&mut Self, &EntityTrackingConfig, &EntityUpdateContext<'_>) -> T) -> T {
        let (config, contour, calibration) = (EntityTrackingConfig::default(), EntityContourConfig::default(), FixCovarianceCalibrationConfig::default());
        let context = EntityUpdateContext { contour: &contour, calibration: &calibration, next_event_log_sequence: 1, region_context_by_island: BTreeMap::new() };
        run(self, &config, &context)
    }

    fn hear(&mut self, call_id: u64, heard_s: f64, position_m: Option<[f64; 3]>) -> BirdEntityUpdate {
        let fix = position_m.map(|position_m| CallFix {
            position_m,
            covariance_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 4.0]],
            horizontal_major_sigma_m: 1.0,
            used_nodes: Vec::new(),
            rejected_nodes: Vec::new(),
        });
        let record = LocalizedCallRecord {
            call_id,
            centre_reference_s: heard_s,
            classifying_node: NodeId(1),
            species_belief: vec![SpeciesScore { label_id: 7, score: 0.9 }],
            clusters: fix.iter().cloned().map(|fix| LocalizedCluster::single(fix, NodeId(1))).collect(),
            fix,
            ..LocalizedCallRecord::default()
        };
        self.with_context(|host, config, context| {
            host.tracking.on_call_record(&record, Some([0.0; 3]), &[], &[], config, context, &mut host.next_bird_entity_id, 0).pop().expect("logged")
        })
    }

    fn maintain(&mut self, now_ms: u64) -> Vec<BirdEntityUpdate> {
        self.with_context(|host, config, context| host.tracking.maintain(now_ms, config, context))
    }
}

/// The reviewer's case: located at 40 s, re-heard by one phone at 98 s.
#[test]
fn an_unlocated_call_advances_last_heard_and_repeats_the_old_position() {
    let mut host = Host::new();
    let located = host.hear(1, 40.0, Some([5.0, 5.0, 3.0]));
    let reheard = host.hear(2, 98.0, None);
    assert_eq!(reheard.bird_entity_id, located.bird_entity_id);
    assert_eq!(reheard.position_east_north_up_m, located.position_east_north_up_m);
    assert_eq!((located.last_heard_reference_sample_index, reheard.last_heard_reference_sample_index), (40 * 48_000, 98 * 48_000));
    assert_eq!(reheard.attributed_call_sources.iter().map(|source| source.call_id).collect::<Vec<_>>(), vec![2]);
}

/// Otherwise the next unlocated call would carry the move, and pass for the call that made it.
#[test]
fn a_position_only_maintenance_moved_is_logged_without_a_call() {
    let mut host = Host::new();
    let located = host.hear(1, 40.0, Some([5.0, 5.0, 3.0]));
    assert!(host.maintain(10_000).is_empty(), "nothing moved");
    let registry = &mut host.tracking.pipelines.get_mut(&0).expect("island 0").registry;
    let entity_id = registry.entities()[0].entity_id;
    // The track took a fix its entity did not follow; maintenance copies the track over.
    registry.get_mut(entity_id).expect("tracked").position_m = Some([9.0, 5.0, 3.0]);
    let updates = host.maintain(20_000);
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].position_east_north_up_m, located.position_east_north_up_m);
    assert!(!updates[0].just_sang && updates[0].attributed_call_sources.is_empty());
}
