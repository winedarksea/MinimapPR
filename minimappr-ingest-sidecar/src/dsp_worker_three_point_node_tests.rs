//! Three single-mic nodes in the automatic cluster: with
//! `localization_height_constrained_enabled` the worker solves them on the
//! published height band (worker level, black box over the published
//! manifests); off, nothing is solved and no record is published.

use super::dsp_worker_coverage_race_tests::{race_config, RaceHarness};
use super::dsp_worker_mixed_cluster_solve_tests::FRAMES_PER_RUN;
use super::dsp_worker_test_node_fixtures::*;
use super::dsp_worker_tests::drain_published_manifests;
use super::*;
use crate::height_constrained_solve_config::HeightConstrainedSolveConfig;
use crate::manifests::LocalizationManifestPayload;
use minimappr_core::height_constrained::localization::HEIGHT_CONSTRAINED_ALGORITHM;

const SITE_FRAME_ID: &str = "three-point-site";
const GEOMETRY_PUSH_REVISION: u64 = 1;
/// Integer-sample delays at 16 kHz quantise each lag to ~2 cm of path.
const PLACED_FIX_TOLERANCE_M: f64 = 1.0;

fn three_point_nodes() -> [FixtureNode; 3] {
    [
        FixtureNode::point("point-a", [0.0, 0.0, 1.5]),
        FixtureNode::point("point-b", [30.0, 0.0, 1.0]),
        FixtureNode::point("point-c", [12.0, 25.0, 2.0]),
    ]
}

async fn three_point_node_session(enabled: bool) -> Vec<DspManifest> {
    let mut config = race_config(false);
    config.localization_solve.height_constrained = HeightConstrainedSolveConfig {
        enabled,
        source_z_min_m: 0.0,
        source_z_max_m: 3.0,
        ..HeightConstrainedSolveConfig::default()
    };
    let mut harness = RaceHarness::new(config).await;
    let nodes = three_point_nodes();
    // Operator placements state each node's surveyed accuracy, which the
    // height-constrained solve requires.
    harness
        .state
        .write()
        .await
        .site_geometry
        .apply_push(fixture_site_geometry_push(
            SITE_FRAME_ID,
            GEOMETRY_PUSH_REVISION,
            &[&nodes[0], &nodes[1], &nodes[2]],
        ))
        .expect("fixture push is valid");
    let source = CoherentPointSource::new([14.0, 9.0, 1.2], FRAMES_PER_RUN);
    for frame_index in 0..FRAMES_PER_RUN {
        harness.advance_clock_ms(FIXTURE_FRAME_DURATION_NS / 1_000_000);
        for node in &nodes {
            let manifest = fixture_frame_manifest(
                harness.storage_root(),
                node,
                frame_index,
                &source,
                &FixtureClusterGeometry::AutomaticGps,
            )
            .await;
            harness.deliver_manifest(manifest).await;
        }
    }
    drain_published_manifests(&mut harness.events)
}

fn localization_results(published: &[DspManifest]) -> Vec<&LocalizationManifestPayload> {
    published
        .iter()
        .filter(|manifest| manifest.manifest_type == "localization_result")
        .filter_map(|manifest| manifest.localization.as_ref())
        .collect()
}

#[tokio::test]
async fn three_point_nodes_publish_a_height_constrained_fix_when_enabled() {
    let published = three_point_node_session(true).await;
    let solved: Vec<&LocalizationManifestPayload> = localization_results(&published)
        .into_iter()
        .filter(|localization| localization.resolved_algorithm == HEIGHT_CONSTRAINED_ALGORITHM)
        .collect();
    let fix = solved.last().expect("a height-constrained localization_result");
    let record = fix.height_constraint.as_ref().expect("the outcome record rides on the manifest");
    assert_eq!(record["outcome"], "horizontal_position");
    assert_eq!(record["height_assumption"]["source_z_max_m"], 3.0);
    let position = fix.position_m.expect("a placed fix");
    let horizontal_error_m = (f64::from(position[0]) - 14.0).hypot(f64::from(position[1]) - 9.0);
    assert!(horizontal_error_m < PLACED_FIX_TOLERANCE_M, "{position:?}");
    // The plane height is the band's middle: an assumption, never measured.
    assert!((f64::from(position[2]) - 1.5).abs() < 1.0e-4, "{position:?}");
    // The clip stays omni: three nodes metres apart are no beamforming array.
    assert!(published.iter().any(|manifest| manifest
        .classifier_render
        .as_ref()
        .is_some_and(|render| render.fallback_reason.as_deref() == Some("single_point_node"))));
}

#[tokio::test]
async fn three_point_nodes_solve_nothing_when_disabled() {
    let published = three_point_node_session(false).await;
    let results = localization_results(&published);
    assert!(!results.is_empty(), "heartbeat / render manifests still publish");
    for localization in results {
        assert!(localization.height_constraint.is_none());
        assert!(localization.position_m.is_none());
        assert_ne!(localization.resolved_algorithm, HEIGHT_CONSTRAINED_ALGORITHM);
    }
}
