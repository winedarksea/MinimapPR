//! An operator's `mount_height` reaching a routed planar node's solve side,
//! in the site frame and in the node's own body frame.

use super::dsp_cluster_sensor_registry_tests::*;
use super::*;
use minimappr_core::localization_sensor_entry::{
    CoordinateProjection, NodeMountHeight, NodePlacement, NodePlacementSource, SiteGeometryPush,
};
use minimappr_core::sirith_array_geometry::SIRITH_PLANAR_MIC_OFFSETS_M;

const ALL_CHANNELS: [usize; 5] = [0, 1, 2, 3, 4];

fn mount_height_placement(mount_height: NodeMountHeight) -> NodePlacement {
    NodePlacement {
        position_m: None,
        position_std_m: None,
        placement_source: NodePlacementSource::OperatorOverride,
        body_to_world_quaternion_wxyz: None,
        operator_orientation_override: false,
        sensor_offsets_m: None,
        sensor_polarity: None,
        mount_height: Some(mount_height),
    }
}

fn push_placement(registry: &mut RegistryUnderTest, revision: u64, placement: Option<NodePlacement>) {
    registry
        .site_geometry
        .apply_push(SiteGeometryPush {
            node_temperature_overrides_c: Default::default(),
            site_frame_id: "registry-site".to_string(),
            geometry_push_revision: revision,
            site_origin: SITE_ORIGIN,
            projection: CoordinateProjection::FlatWgs84Series,
            node_placements: placement.map(|placement| ("planar-a".to_string(), placement)).into_iter().collect(),
        })
        .unwrap();
}

fn push_mount_height(registry: &mut RegistryUnderTest, revision: u64, mount_height: Option<NodeMountHeight>) {
    push_placement(registry, revision, mount_height.map(mount_height_placement));
}

/// A planar packet as firmware sends it: no `half_space`; a fallback position solves node-local.
fn firmware_planar_node(position_source: &str, pitch_deg: f64, roll_deg: f64) -> serde_json::Value {
    let mut node = gps_node(&SIRITH_PLANAR_MIC_OFFSETS_M, 0.0);
    node["node_type"] = "sirith_planar".into();
    node["orientation"] = serde_json::json!({"yaw_deg": 0.0, "pitch_deg": pitch_deg, "roll_deg": roll_deg});
    node["metadata"] = serde_json::json!({"gps": {"position_source": position_source}});
    node
}

fn routed_layout(registry: &mut RegistryUnderTest, node: &serde_json::Value, step: u128) -> Arc<SolveSensorLayout> {
    let manifest = manifest(Some(node.clone()));
    route(registry, "planar-a", &manifest, 5, RATE_HZ, step * SECOND_NS).route.layout
}

fn assert_up_direction(layout: &SolveSensorLayout, expected: [f32; 3], context: &str) {
    for (actual, expected) in layout.up_direction.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-6, "{context}: {:?} vs {expected:?}", layout.up_direction);
    }
}

fn solve_side(registry: &mut RegistryUnderTest, node: &serde_json::Value, step: u128) -> (SolveBufferScope, HalfSpace) {
    let layout = routed_layout(registry, node, step);
    (layout.buffer_scope, layout.solve_half_space(&ALL_CHANNELS))
}

#[test]
fn a_pushed_change_reaches_the_next_packet_and_clearing_it_returns_to_the_default() {
    let mut registry = registry();
    let node = firmware_planar_node("gps", 0.0, 0.0);
    let in_site = |side| (SolveBufferScope::AutomaticSiteCluster, side);
    assert_eq!(solve_side(&mut registry, &node, 1), in_site(HalfSpace::Upper));
    push_mount_height(&mut registry, 1, Some(NodeMountHeight::Elevated));
    assert_eq!(solve_side(&mut registry, &node, 2), in_site(HalfSpace::Lower));
    push_mount_height(&mut registry, 2, Some(NodeMountHeight::NearGround));
    assert_eq!(solve_side(&mut registry, &node, 3), in_site(HalfSpace::Upper));
    push_mount_height(&mut registry, 3, None);
    assert_eq!(solve_side(&mut registry, &node, 4), in_site(HalfSpace::Upper));
}

#[test]
fn a_site_frame_solve_keeps_the_world_side_of_an_upside_down_board() {
    let mut registry = registry();
    push_mount_height(&mut registry, 1, Some(NodeMountHeight::NearGround));
    let node = firmware_planar_node("gps", 0.0, 180.0);
    assert_eq!(solve_side(&mut registry, &node, 1).1, HalfSpace::Upper);
}

#[test]
fn a_body_frame_solve_keeps_the_world_side_and_learns_which_way_is_up() {
    for (pitch_deg, roll_deg, up_in_body_frame) in [
        (0.0, 0.0, [0.0, 0.0, 1.0]),
        (30.0, 0.0, [-0.5, 0.0, 0.866_025_4]),
        (0.0, 180.0, [0.0, 0.0, -1.0]),
        (90.0, 0.0, [-1.0, 0.0, 0.0]),
    ] {
        let node = firmware_planar_node("gps_fallback", pitch_deg, roll_deg);
        for (mount_height, side) in [(NodeMountHeight::NearGround, HalfSpace::Upper), (NodeMountHeight::Elevated, HalfSpace::Lower)] {
            let mut registry = registry();
            push_mount_height(&mut registry, 1, Some(mount_height));
            let context = format!("pitch {pitch_deg} roll {roll_deg} {mount_height:?}");
            let layout = routed_layout(&mut registry, &node, 1);
            assert_eq!(layout.buffer_scope, SolveBufferScope::NodeLocal, "{context}");
            assert_eq!(layout.solve_half_space(&ALL_CHANNELS), side, "{context}");
            assert_up_direction(&layout, up_in_body_frame, &context);
        }
    }
}

#[test]
fn a_node_that_starts_solving_in_the_site_frame_gets_the_world_up_back() {
    let mut registry = registry();
    let up_after = |registry: &mut RegistryUnderTest, position_source: &str, step| {
        routed_layout(registry, &firmware_planar_node(position_source, 0.0, 180.0), step)
    };
    assert_up_direction(&up_after(&mut registry, "gps_fallback", 1), [0.0, 0.0, -1.0], "body frame");
    assert_up_direction(&up_after(&mut registry, "gps", 2), [0.0, 0.0, 1.0], "site frame");
}

#[test]
fn an_identity_orientation_override_replaces_the_reported_one_in_a_body_frame_solve() {
    // Python sends "level" as the flag alone; the packet still says upside down.
    let mut registry = registry();
    let level = NodePlacement {
        operator_orientation_override: true,
        ..mount_height_placement(NodeMountHeight::NearGround)
    };
    push_placement(&mut registry, 1, Some(level));
    let layout = routed_layout(&mut registry, &firmware_planar_node("gps_fallback", 0.0, 180.0), 1);
    assert_eq!(layout.buffer_scope, SolveBufferScope::NodeLocal);
    assert_eq!(layout.solve_half_space(&ALL_CHANNELS), HalfSpace::Upper);
    assert_up_direction(&layout, [0.0, 0.0, 1.0], "level override");
}
