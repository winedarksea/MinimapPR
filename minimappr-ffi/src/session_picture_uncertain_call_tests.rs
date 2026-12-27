//! Uncertain calls count against a limit of their own in every phone's picture.

use minimappr_core::mesh::event_log::SessionEventLog;
use minimappr_core::mesh::regionally_uncertain_labels::RegionallyUncertainLabels;
use minimappr_core::protocol::NodeId;

use super::tests::{detection, membership};
use super::{SessionPictureBuilder, SessionPictureLimits};

const ROBIN: u32 = 811;
const VAGRANT: u32 = 812;
const NODE: NodeId = NodeId(1);

fn labels() -> RegionallyUncertainLabels {
    RegionallyUncertainLabels::new([VAGRANT], 0.7, None)
}

/// One call per (label, score), ids from 1, as the host logs them.
fn log_of(calls: &[(u32, f32)]) -> SessionEventLog {
    let mut log = SessionEventLog::from_mirror(&[]);
    for (index, (label, score)) in calls.iter().enumerate() {
        let id = index as u64 + 1;
        log.append(1, &detection(NODE, id, *label, *score)).expect("logged");
        log.append(1, &membership(id, NODE, id, id as i64, *label, false)).expect("logged");
    }
    log
}

fn call_ids(builder: &SessionPictureBuilder, label: u32) -> Vec<u64> {
    builder.calls.iter().filter(|call| call.headline_label().map(|top| top.label_id) == Some(label)).map(|call| call.call_id).collect()
}

fn detection_count(builder: &SessionPictureBuilder, label: u32) -> usize {
    builder.detections.iter().filter(|entry| entry.detection.species_scores[0].label_id == label).count()
}

#[test]
fn uncertain_calls_push_only_each_other_out() {
    let limits = SessionPictureLimits::default();
    let robin_count = limits.recent_call_capacity as u64;
    let mut heard = vec![(ROBIN, 0.8); limits.recent_call_capacity];
    heard.extend(vec![(VAGRANT, 0.4); 200]);
    let mut builder = SessionPictureBuilder::default();
    builder.set_regionally_uncertain_labels(labels());
    builder.absorb(log_of(&heard).entries());
    assert_eq!(call_ids(&builder, ROBIN), (1..=robin_count).collect::<Vec<_>>());
    let newest = robin_count + 200;
    let kept = limits.recent_uncertain_call_capacity as u64;
    assert_eq!(call_ids(&builder, VAGRANT), (newest - kept + 1..=newest).collect::<Vec<_>>(), "the newest of them");
    assert_eq!((detection_count(&builder, ROBIN), detection_count(&builder, VAGRANT)), (limits.recent_detection_capacity, limits.recent_uncertain_detection_capacity));
}

#[test]
fn a_sure_call_of_a_rare_species_counts_with_the_ordinary_ones() {
    let limits = SessionPictureLimits::default();
    let mut builder = SessionPictureBuilder::default();
    builder.set_regionally_uncertain_labels(labels());
    builder.absorb(log_of(&vec![(VAGRANT, 0.7); 200]).entries());
    assert_eq!(call_ids(&builder, VAGRANT).len(), limits.recent_call_capacity);
}

/// A joiner reads the log before it has worked out what is rare here.
#[test]
fn a_phone_that_learns_the_labels_late_shows_the_same_calls() {
    let heard: Vec<(u32, f32)> = (0..300).map(|index| if index % 6 == 0 { (ROBIN, 0.8) } else { (VAGRANT, 0.4) }).collect();
    let log = log_of(&heard);
    let mut host = SessionPictureBuilder::default();
    host.set_regionally_uncertain_labels(labels());
    host.absorb(log.entries());
    let mut joiner = SessionPictureBuilder::default();
    joiner.absorb(log.entries());
    assert!(call_ids(&joiner, ROBIN).len() < call_ids(&host, ROBIN).len(), "crowded out before the labels are known");
    joiner.set_regionally_uncertain_labels(labels());
    joiner.absorb(log.entries());
    let all_ids = |builder: &SessionPictureBuilder| builder.calls.iter().map(|call| call.call_id).collect::<Vec<_>>();
    assert_eq!(all_ids(&joiner), all_ids(&host));
    assert_eq!((call_ids(&joiner, ROBIN).len(), call_ids(&joiner, VAGRANT).len()), (50, 10));
}

/// Host without the model, or an older one: both labels sit in one call. The likely one keeps the headline.
#[test]
fn an_uncertain_label_never_takes_a_calls_headline_from_a_likely_one() {
    for vagrant_first in [true, false] {
        let mut reports = [(1, ROBIN, 0.3), (2, VAGRANT, 0.6)];
        if vagrant_first {
            reports.reverse();
        }
        let mut log = SessionEventLog::from_mirror(&[]);
        for (sequence, label, score) in reports {
            log.append(1, &detection(NODE, sequence, label, score)).expect("logged");
            log.append(1, &membership(1, NODE, sequence, 1, label, false)).expect("logged");
        }
        let mut builder = SessionPictureBuilder::default();
        builder.set_regionally_uncertain_labels(labels());
        builder.absorb(log.entries());
        assert_eq!(call_ids(&builder, ROBIN), vec![1]);
    }
}

/// Slices of any length, also with marks and a rewritten tail between them, end in the same calls as one read.
#[test]
fn a_log_folded_in_slices_gives_the_same_picture() {
    let heard: Vec<(u32, f32)> = (0..300).map(|index| if index % 6 == 0 { (ROBIN, 0.8) } else { (VAGRANT, 0.4) }).collect();
    let log = log_of(&heard);
    let summary = |builder: &SessionPictureBuilder| format!("{:?} {:?}", builder.calls, builder.detections);
    let mut whole = SessionPictureBuilder::default();
    whole.limits.entries_read_per_slice = usize::MAX / 2;
    whole.set_regionally_uncertain_labels(labels());
    whole.absorb(log.entries());
    for slice in [1, 7, 256] {
        let mut sliced = SessionPictureBuilder::default();
        sliced.limits.entries_read_per_slice = slice;
        assert!(!sliced.absorb_slice(&log.entries()[..400]), "slice {slice}");
        sliced.absorb(&log.entries()[..400]);
        sliced.set_regionally_uncertain_labels(labels());
        assert!(!sliced.absorb_slice(log.entries()));
        sliced.absorb(log.entries());
        assert_eq!(summary(&sliced), summary(&whole), "slice {slice}");
        let mut rewritten = log.entries()[..500].to_vec();
        rewritten.extend(log.entries()[500..].iter().map(|entry| minimappr_core::protocol::mesh_messages::EventLogEntry { host_term: 2, ..entry.clone() }));
        sliced.absorb_slice(&rewritten);
        sliced.absorb(&rewritten);
        assert_eq!(summary(&sliced), summary(&whole), "slice {slice}, tail rewritten");
    }
}
