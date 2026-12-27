//! Only some phones hold the BirdNET model, so only they know what is
//! unlikely here: their mark keeps an uncertain call apart on every phone.

mod support;

use minimappr_ffi::mesh_device_classification::FieldSpeciesScore;
use minimappr_ffi::mesh_device_session_region::FieldSessionRegion;
use minimappr_ffi::session_picture::{FieldPictureCall, FieldSessionPicture};
use support::synthetic_acoustic_pair::{BirdCall, PairWorld};
use support::two_phone_session::{world_with_classifiers, SECOND_NS, STEP_NS};

const HOST: usize = 0;
const JOINER: usize = 1;
const FAINT_ROBIN: FieldSpeciesScore = FieldSpeciesScore { label_id: 811, score: 0.30 };
const VAGRANT: FieldSpeciesScore = FieldSpeciesScore { label_id: 812, score: 0.60 };
const UNUSUAL_SPECIES_REPORT_SCORE: f32 = 0.7;
const CALL_STARTS_S: [f64; 2] = [20.0, 27.0];
const REGION: FieldSessionRegion = FieldSessionRegion { latitude_degrees: 44.987, longitude_degrees: -93.258, birdnet_week: 45 };
const OTHER_REGION: FieldSessionRegion = FieldSessionRegion { latitude_degrees: 30.27, longitude_degrees: -97.74, birdnet_week: 45 };

/// Runs a session in a shared region. `with_model` phones hold the list.
fn run(with_model: &[usize], set_reports: impl Fn(&mut PairWorld)) -> [FieldSessionPicture; 2] {
    let mut world = world_with_classifiers([0; 16], true);
    world.run_until(8 * SECOND_NS, STEP_NS);
    let region = world.phones[HOST].device.publish_session_region(Some(REGION)).expect("the host shares its region");
    for phone in with_model {
        world.phones[*phone].device.set_regionally_unlikely_labels(vec![VAGRANT.label_id], UNUSUAL_SPECIES_REPORT_SCORE, region);
    }
    set_reports(&mut world);
    for true_start_s in CALL_STARTS_S {
        world.bird_calls.push(BirdCall { true_start_s, position_m: [7.0, 5.7], amplitude: 0.05 });
    }
    world.run_until(36 * SECOND_NS, STEP_NS);
    [HOST, JOINER].map(|phone| world.phones[phone].device.session_picture(world.phones[phone].local_ns(world.true_now_ns)))
}

fn calls_of(picture: &FieldSessionPicture, label_id: u32) -> Vec<&FieldPictureCall> {
    picture.calls.iter().filter(|call| call.label_id == Some(label_id)).collect()
}

fn headlines(picture: &FieldSessionPicture) -> Vec<(u64, Option<u32>, Option<f32>, Vec<u32>)> {
    picture.calls.iter().map(|call| (call.call_id, call.label_id, call.best_score, call.heard_by_node_ids.clone())).collect()
}

/// The robin keeps its calls; the vagrant is listed apart and tracks nothing.
fn assert_kept_apart(pictures: &[FieldSessionPicture; 2]) {
    assert_eq!(headlines(&pictures[HOST]), headlines(&pictures[JOINER]));
    for picture in pictures {
        assert_eq!(calls_of(picture, FAINT_ROBIN.label_id).len(), CALL_STARTS_S.len(), "{:#?}", picture.calls);
        let vagrant_calls = calls_of(picture, VAGRANT.label_id);
        assert_eq!(vagrant_calls.len(), CALL_STARTS_S.len(), "{:#?}", picture.calls);
        assert!(vagrant_calls.iter().all(|call| !call.localizable && call.bird_entity_ids.is_empty() && call.regionally_unlikely), "{vagrant_calls:#?}");
        assert!(calls_of(picture, FAINT_ROBIN.label_id).iter().all(|call| !call.regionally_unlikely));
        assert!(picture.entities.iter().all(|entity| entity.species.iter().all(|species| species.label_id != VAGRANT.label_id)), "{:#?}", picture.entities);
    }
}

fn joiner_reports_both(world: &mut PairWorld) {
    world.phones[JOINER].fake_classification = Some(FAINT_ROBIN);
    world.phones[JOINER].fake_apart_classification = Some(VAGRANT);
}

#[test]
fn a_host_without_the_model_keeps_the_joiners_uncertain_calls_apart() {
    assert_kept_apart(&run(&[JOINER], joiner_reports_both));
}

#[test]
fn a_joiner_without_the_model_shows_what_the_host_with_it_shows() {
    let host_reports_both = |world: &mut PairWorld| {
        world.phones[HOST].fake_classification = Some(FAINT_ROBIN);
        world.phones[HOST].fake_apart_classification = Some(VAGRANT);
    };
    assert_kept_apart(&run(&[HOST], host_reports_both));
}

/// The other phone sends the species unmarked: an older build, or one that has not worked the list out yet.
#[test]
fn a_mark_on_one_of_two_reports_of_a_call_counts_for_both() {
    let pictures = run(&[JOINER], |world| {
        world.phones[HOST].fake_classification = Some(VAGRANT);
        world.phones[JOINER].fake_classification = Some(VAGRANT);
    });
    assert_eq!(headlines(&pictures[HOST]), headlines(&pictures[JOINER]));
    for picture in &pictures {
        let last_call = picture.calls.last().expect("listed");
        assert_eq!((last_call.label_id, last_call.heard_by_node_ids.len()), (Some(VAGRANT.label_id), 2), "{:#?}", picture.calls);
        assert_eq!(picture.calls.len(), CALL_STARTS_S.len(), "one call per sound: {:#?}", picture.calls);
        assert!(picture.calls.iter().all(|call| call.regionally_unlikely), "{:#?}", picture.calls);
        assert!(!last_call.localizable && last_call.bird_entity_ids.is_empty(), "{last_call:#?}");
    }
}

/// Nobody can tell: the species is an ordinary one on both phones.
#[test]
fn two_phones_without_the_model_agree() {
    let pictures = run(&[], |world| {
        world.phones[HOST].fake_classification = Some(VAGRANT);
        world.phones[JOINER].fake_classification = Some(VAGRANT);
    });
    assert_eq!(headlines(&pictures[HOST]), headlines(&pictures[JOINER]));
    for picture in &pictures {
        assert_eq!(calls_of(picture, VAGRANT.label_id).len(), CALL_STARTS_S.len(), "{:#?}", picture.calls);
        assert!(picture.calls.iter().all(|call| call.localizable && !call.regionally_unlikely), "{:#?}", picture.calls);
    }
}

/// A stored fix from elsewhere is shared before GPS arrives. Where the
/// session really is, the species is an ordinary one, and the joiner goes on
/// marking by its old list until it has worked out the new one.
#[test]
fn a_new_region_ends_the_marks_of_the_old_one() {
    let mut world = world_with_classifiers([0; 16], true);
    world.run_until(8 * SECOND_NS, STEP_NS);
    let region = world.phones[HOST].device.publish_session_region(Some(REGION)).expect("shared");
    world.phones[JOINER].device.set_regionally_unlikely_labels(vec![VAGRANT.label_id], UNUSUAL_SPECIES_REPORT_SCORE, region);
    let vagrant_call_at = |world: &mut PairWorld, true_start_s: f64, score: f32| {
        for phone in &mut world.phones {
            phone.fake_classification = Some(FieldSpeciesScore { score, ..VAGRANT });
        }
        world.bird_calls.push(BirdCall { true_start_s, position_m: [7.0, 5.7], amplitude: 0.05 });
        world.run_until((true_start_s as i64 + 6) * SECOND_NS, STEP_NS);
    };
    vagrant_call_at(&mut world, 20.0, VAGRANT.score);
    let marked = world.phones[HOST].device.session_picture(world.phones[HOST].local_ns(world.true_now_ns));
    assert!(marked.calls.len() == 1 && marked.calls[0].regionally_unlikely, "{:#?}", marked.calls);

    let other_region = world.phones[HOST].device.publish_session_region(Some(OTHER_REGION)).expect("shared");
    vagrant_call_at(&mut world, 27.0, VAGRANT.score);
    world.phones[JOINER].device.set_regionally_unlikely_labels(Vec::new(), UNUSUAL_SPECIES_REPORT_SCORE, other_region);
    vagrant_call_at(&mut world, 34.0, VAGRANT.score);
    vagrant_call_at(&mut world, 41.0, 0.9);

    let pictures = [HOST, JOINER].map(|phone| world.phones[phone].device.session_picture(world.phones[phone].local_ns(world.true_now_ns)));
    assert_eq!(headlines(&pictures[HOST]), headlines(&pictures[JOINER]));
    for picture in &pictures {
        assert_eq!(picture.calls.len(), 4, "{:#?}", picture.calls);
        assert!(picture.calls.iter().all(|call| !call.regionally_unlikely), "{:#?}", picture.calls);
        assert!(picture.calls[1..].iter().all(|call| call.localizable), "{:#?}", picture.calls);
    }
}
