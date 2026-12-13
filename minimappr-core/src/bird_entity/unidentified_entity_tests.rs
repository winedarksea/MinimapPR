//! A localized source with no species: dropped at surfacing by default (the
//! server's rule), an unidentified entity when the phone mesh surfaces it,
//! which a later named call of the same bird joins and names.

use super::config::BirdEntityConfig;
use super::entity_pipeline::{EntityPipelineDetection, WildlifeEntityPipeline};
use super::model::SpatialDisplayMode;
use crate::wildlife_tracking::species_log_odds::UNKNOWN_LABEL;
use crate::wildlife_tracking::tracker_config::PerchedTrackerConfig;
use crate::wildlife_tracking::Position3;

const NANOSECONDS_PER_SECOND: i64 = 1_000_000_000;
const ROBIN: &str = "103";

fn placed_call(detection_id: &str, seconds: i64, label: &str, confidence: f64, position_m: Position3) -> EntityPipelineDetection {
    let species_evidence = if label == UNKNOWN_LABEL { Vec::new() } else { vec![(label.to_string(), confidence)] };
    EntityPipelineDetection {
        detection_id: detection_id.to_string(),
        event_time_ns: seconds * NANOSECONDS_PER_SECOND,
        label: label.to_string(),
        confidence,
        species_evidence,
        spatial_display_mode: SpatialDisplayMode::Localized,
        reporting_node_id: Some("1".to_string()),
        reporting_node_position_m: Some([0.0, 0.0, 1.4]),
        position_m: Some(position_m),
        covariance_m2: Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 4.0]]),
        range_projection_mode: None,
    }
}

fn pipeline(surface_unattributed_localized_sources: bool) -> WildlifeEntityPipeline {
    let entity_config = BirdEntityConfig { surface_unattributed_localized_sources, ..BirdEntityConfig::default() };
    WildlifeEntityPipeline::new(PerchedTrackerConfig::default(), entity_config)
}

#[test]
fn an_unnamed_placed_source_is_dropped_unless_surfacing_is_on() {
    let unnamed = placed_call("call-1", 10, UNKNOWN_LABEL, 0.0, [8.0, 6.0, 3.0]);
    let mut server = pipeline(false);
    assert_eq!(server.process(&unnamed).entity_id(), None);
    assert!(server.registry.entities().is_empty());

    let mut phone_mesh = pipeline(true);
    let entity_id = phone_mesh.process(&unnamed).entity_id().expect("surfaced as an unidentified bird");
    let entity = phone_mesh.registry.get(entity_id).expect("entity");
    assert_eq!(entity.species_top_label, UNKNOWN_LABEL);
    assert!(entity.species_belief.is_empty(), "no species believed: {:?}", entity.species_belief);
    assert!(entity.position_m.is_some(), "the bird is placed");
}

#[test]
fn a_later_named_call_names_the_unidentified_entity_and_unnamed_calls_rejoin_it() {
    let mut phone_mesh = pipeline(true);
    let first = phone_mesh.process(&placed_call("call-1", 10, UNKNOWN_LABEL, 0.0, [8.0, 6.0, 3.0])).entity_id().expect("unidentified");
    let named = phone_mesh.process(&placed_call("call-2", 20, ROBIN, 0.8, [8.3, 6.1, 3.0])).entity_id();
    assert_eq!(named, Some(first), "the same bird gains its species");
    let entity = phone_mesh.registry.get(first).expect("entity");
    assert_eq!(entity.species_top_label, ROBIN);
    assert!(entity.species_belief.iter().all(|(label, _)| label != UNKNOWN_LABEL), "{:?}", entity.species_belief);

    let unnamed_again = phone_mesh.process(&placed_call("call-3", 30, UNKNOWN_LABEL, 0.0, [8.1, 5.9, 3.0])).entity_id();
    assert_eq!(unnamed_again, Some(first), "an unnamed call of a named bird joins it");
    assert_eq!(phone_mesh.registry.get(first).expect("entity").species_top_label, ROBIN, "an unnamed call never un-names it");

    let far = phone_mesh.process(&placed_call("call-4", 31, UNKNOWN_LABEL, 0.0, [60.0, -40.0, 3.0])).entity_id();
    assert!(far.is_some_and(|far| far != first), "an unnamed source far away is another bird");
}

#[test]
fn only_a_confident_named_call_names_an_unidentified_entity() {
    let mut phone_mesh = pipeline(true);
    let floor = phone_mesh.registry.config().unidentified_entity_naming_min_confidence;
    let unidentified = phone_mesh.process(&placed_call("call-1", 10, UNKNOWN_LABEL, 0.0, [8.0, 6.0, 3.0])).entity_id().expect("unidentified");
    let doubtful = phone_mesh.process(&placed_call("call-2", 20, ROBIN, floor * 0.5, [8.3, 6.1, 3.0])).entity_id();
    assert!(doubtful.is_some_and(|doubtful| doubtful != unidentified), "a doubtful label stays its own bird");
    assert_eq!(phone_mesh.registry.get(unidentified).expect("entity").species_top_label, UNKNOWN_LABEL, "not named by it");

    let mut phone_mesh = pipeline(true);
    let unidentified = phone_mesh.process(&placed_call("call-1", 10, UNKNOWN_LABEL, 0.0, [8.0, 6.0, 3.0])).entity_id().expect("unidentified");
    let confident = phone_mesh.process(&placed_call("call-2", 20, ROBIN, floor, [8.3, 6.1, 3.0])).entity_id();
    assert_eq!(confident, Some(unidentified), "a confident label names it");
    assert_eq!(phone_mesh.registry.get(unidentified).expect("entity").species_top_label, ROBIN);
}
