//! A species rare here, scored low by the joiner, in a two-phone session
//! whose host scores the same calls as a likely species: both phones list
//! it, and the likely species' calls, bearings and birds stay its own.

mod support;

use minimappr_ffi::mesh_device_classification::FieldSpeciesScore;
use minimappr_ffi::session_picture::{FieldPictureCall, FieldSessionPicture};
use support::synthetic_acoustic_pair::BirdCall;
use support::two_phone_session::{world_with_classifiers, HOST_NODE_ID, JOINER_NODE_ID, SECOND_NS, STEP_NS};

const ROBIN: FieldSpeciesScore = FieldSpeciesScore { label_id: 811, score: 0.55 };
/// Scores above the robin and above the localize-to-track and entity-naming scores (0.5).
const UNCERTAIN_VAGRANT: FieldSpeciesScore = FieldSpeciesScore { label_id: 812, score: 0.65 };
const UNUSUAL_SPECIES_REPORT_SCORE: f32 = 0.7;
const CALL_STARTS_S: [f64; 3] = [20.0, 27.0, 34.0];

fn calls_of(picture: &FieldSessionPicture, label_id: u32) -> Vec<&FieldPictureCall> {
    picture.calls.iter().filter(|call| call.label_id == Some(label_id)).collect()
}

#[test]
fn both_phones_list_an_uncertain_species_that_changes_no_likely_call_or_bird() {
    let mut world = world_with_classifiers([0; 16], true);
    for phone in &world.phones {
        phone.device.set_regionally_unlikely_labels(vec![UNCERTAIN_VAGRANT.label_id], UNUSUAL_SPECIES_REPORT_SCORE, None);
    }
    world.phones[0].fake_classification = Some(ROBIN);
    world.phones[1].fake_classification = Some(UNCERTAIN_VAGRANT);
    for true_start_s in CALL_STARTS_S {
        world.bird_calls.push(BirdCall { true_start_s, position_m: [7.0, 5.7], amplitude: 0.05 });
    }
    world.run_until(45 * SECOND_NS, STEP_NS);
    for phone in &world.phones {
        let picture = phone.device.session_picture(phone.local_ns(world.true_now_ns));
        let robin_calls = calls_of(&picture, ROBIN.label_id);
        assert_eq!(robin_calls.len(), CALL_STARTS_S.len(), "{:#?}", picture.calls);
        for call in robin_calls {
            assert_eq!((call.best_score, &call.heard_by_node_ids), (Some(ROBIN.score), &vec![HOST_NODE_ID]));
            assert!(call.localizable && call.couple_bearing_call_id == Some(call.call_id), "{call:#?}");
        }
        let vagrant_calls = calls_of(&picture, UNCERTAIN_VAGRANT.label_id);
        assert_eq!(vagrant_calls.len(), CALL_STARTS_S.len(), "{:#?}", picture.calls);
        for call in vagrant_calls {
            assert_eq!((call.best_score, &call.heard_by_node_ids), (Some(UNCERTAIN_VAGRANT.score), &vec![JOINER_NODE_ID]));
            assert!(!call.localizable && call.bird_entity_ids.is_empty() && call.onset_session_time_ns.is_some(), "{call:#?}");
        }
        assert!(!picture.entities.is_empty());
        assert!(picture.entities.iter().all(|entity| entity.species.iter().all(|species| species.label_id == ROBIN.label_id)), "{:#?}", picture.entities);
        assert!(picture.couple_bearings.iter().all(|bearing| bearing.label_id == Some(ROBIN.label_id)));
    }
}
