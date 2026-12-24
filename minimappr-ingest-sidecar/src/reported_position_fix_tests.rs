//! Plan 4I: the shared policy fixture (also read by
//! `tests/test_reported_position_fix.py`) run through the sidecar's real
//! node-context parse and placement resolution, plus heading de-rotation.

use std::collections::BTreeMap;

use minimappr_core::localization_sensor_entry::{
    CoordinateProjection, GeodeticOrigin, NodePlacement, NodePlacementSource,
    SensorPositionSource, SiteGeometryPush,
};
use minimappr_core::sensor_world_position::{
    body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg, sensor_world_position_m,
};
use serde_json::{json, Value};

use super::*;
use crate::dsp_geometry_config::{
    effective_reported_fix, reported_node_fix_from_node_context, NodePlacementResolution,
    SiteGeometryState,
};

const POLICY_CASES_JSON: &str =
    include_str!("../../tests/fixtures/reported_position_fix_policy_cases.json");
const FRAME_SECTION_CASES_JSON: &str =
    include_str!("../../tests/fixtures/mmb3_frame_section_parity_cases.json");
const NODE_ID: &str = "node-a";
const TOLERANCE: f64 = 1e-9;
const SITE_ORIGIN: GeodeticOrigin = GeodeticOrigin {
    lat: 47.62,
    lon: -122.35,
    alt_m: 40.0,
};

fn policy_from_case(policy: &Value) -> ReportedPositionFixPolicy {
    ReportedPositionFixPolicy {
        enabled: policy["reported_position_fix_enabled"].as_bool().unwrap(),
        gps_uere_m: policy["position_fix_gps_uere_m"].as_f64().unwrap(),
        stationary_position_std_floor_m: policy["position_fix_stationary_std_floor_m"]
            .as_f64()
            .unwrap(),
    }
}

/// `node_context.node` as the envelope builds it, with the decoded section
/// stored under `metadata.reported_position_fix`.
fn node_context(header: &Value, position_fix: &Value) -> Value {
    let mut metadata = json!({"gps": {"position_source": header["position_source"]}});
    if !position_fix.is_null() {
        metadata[POSITION_FIX_NODE_CONTEXT_KEY] = position_fix.clone();
    }
    json!({
        "position_geo": {"lat": header["lat"], "lon": header["lon"], "alt_m": header["alt_m"]},
        "metadata": metadata,
    })
}

fn placement(
    placement_source: NodePlacementSource,
    position_std_m: Option<f64>,
    orientation: Option<[f64; 4]>,
    operator_orientation_override: bool,
) -> NodePlacement {
    NodePlacement {
        position_m: Some([3.0, -4.0, 0.5]),
        position_std_m,
        placement_source,
        body_to_world_quaternion_wxyz: orientation,
        operator_orientation_override,
        sensor_offsets_m: None,
        sensor_polarity: None,
        mount_height: None,
    }
}

fn pushed_state(placement: Option<NodePlacement>) -> SiteGeometryState {
    match placement {
        None => SiteGeometryState::default(),
        Some(placement) => SiteGeometryState::from_push(SiteGeometryPush {
            node_temperature_overrides_c: BTreeMap::new(),
            site_frame_id: "site-4i".to_string(),
            geometry_push_revision: 1,
            site_origin: SITE_ORIGIN,
            projection: CoordinateProjection::FlatWgs84Series,
            node_placements: BTreeMap::from([(NODE_ID.to_string(), placement)]),
        })
        .unwrap(),
    }
}

fn assert_optional_near(actual: Option<f64>, expected: &Value, context: &str) {
    match (actual, expected.as_f64()) {
        (None, None) => {}
        (Some(actual), Some(expected)) => {
            assert!((actual - expected).abs() < TOLERANCE, "{context}: {actual} vs {expected}")
        }
        (actual, _) => panic!("{context}: {actual:?} vs {expected}"),
    }
}

#[test]
fn shared_policy_fixture_resolves_like_python() {
    let fixture: Value = serde_json::from_str(POLICY_CASES_JSON).unwrap();
    let cases = fixture["policy_cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let policy = policy_from_case(&case["policy"]);
        let fix = reported_node_fix_from_node_context(&node_context(
            &case["header"],
            &case["position_fix"],
        ))
        .unwrap();
        let expected = &case["expected"];

        let effective = effective_reported_fix(&fix, &policy);
        let expected_reported = &expected["reported_fix"];
        match (effective, expected_reported.is_null()) {
            (None, true) => {}
            (Some(effective), false) => {
                assert_optional_near(Some(effective.lat_deg), &expected_reported["lat_deg"], name);
                assert_optional_near(Some(effective.lon_deg), &expected_reported["lon_deg"], name);
                assert_optional_near(Some(effective.alt_m), &expected_reported["alt_m"], name);
                assert_optional_near(
                    effective.reported_accuracy_m,
                    &expected_reported["reported_accuracy_m"],
                    name,
                );
            }
            (effective, _) => panic!("{name}: effective fix {effective:?} vs {expected_reported}"),
        }

        // A push holds one placement per node; Python's builder already chose
        // the operator override over the stationary estimate.
        let pushed = if let Some(operator) = case.get("operator_override") {
            Some(placement(
                NodePlacementSource::OperatorOverride,
                operator["position_std_m"].as_f64(),
                None,
                false,
            ))
        } else {
            case.get("stationary_estimate").map(|estimate| {
                placement(
                    NodePlacementSource::StationaryEstimate,
                    estimate["position_std_m"].as_f64(),
                    None,
                    false,
                )
            })
        };
        let mut state =
            pushed_state(pushed).with_reported_position_fix_policy(policy);
        let resolution = state.resolve_node_placement(NODE_ID, Some(&fix));
        let authority = expected["authority"].as_str().unwrap();
        match resolution {
            NodePlacementResolution::Placed {
                position_source,
                position_std_m,
                ..
            } => {
                let expected_source = match authority {
                    "operator_override" => SensorPositionSource::OperatorOverride,
                    "stationary_estimate" => SensorPositionSource::StationaryEstimate,
                    "reported_gps" => SensorPositionSource::ReportedGps,
                    other => panic!("{name}: placed, expected authority {other}"),
                };
                assert_eq!(position_source, expected_source, "{name}");
                assert_optional_near(position_std_m, &expected["position_std_m"], name);
            }
            NodePlacementResolution::Untrusted { .. } => {
                assert_eq!(authority, "untrusted", "{name}");
            }
        }
    }
}

#[test]
fn derotation_quaternion_undoes_the_firmware_baked_heading() {
    let fixture: Value = serde_json::from_str(POLICY_CASES_JSON).unwrap();
    for case in fixture["derotation_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let derotation =
            baked_heading_derotation_quaternion_wxyz(case["baked_heading_deg"].as_f64().unwrap());
        let baked: Vec<[f64; 3]> = serde_json::from_value(case["baked_offsets_m"].clone()).unwrap();
        let expected: Vec<[f64; 3]> =
            serde_json::from_value(case["expected_body_offsets_m"].clone()).unwrap();
        for (baked_offset, expected_offset) in baked.iter().zip(&expected) {
            let body = sensor_world_position_m([0.0; 3], Some(derotation), *baked_offset);
            for axis in 0..3 {
                assert!(
                    (body[axis] - expected_offset[axis]).abs() < 1e-12,
                    "{name}: {body:?} vs {expected_offset:?}"
                );
            }
        }
    }
}

fn fix_with_baked_heading(baked_heading_deg: f64) -> crate::dsp_geometry_config::ReportedNodeFix {
    let header = json!({"lat": 47.62, "lon": -122.35, "alt_m": 40.0, "position_source": "gps_nmea_uart"});
    let section = json!({"latitude_deg": 47.62, "longitude_deg": -122.35, "baked_heading_deg": baked_heading_deg});
    reported_node_fix_from_node_context(&node_context(&header, &section)).unwrap()
}

fn placed_orientation(resolution: NodePlacementResolution) -> Option<[f64; 4]> {
    match resolution {
        NodePlacementResolution::Placed {
            body_to_world_quaternion_wxyz,
            ..
        } => body_to_world_quaternion_wxyz,
        other => panic!("expected a placement, got {other:?}"),
    }
}

#[test]
fn operator_orientation_override_is_not_applied_on_top_of_the_baked_heading() {
    let override_orientation = body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg(30.0, 5.0, -2.0);
    let baked_heading_deg = 120.5;
    let body_offset = [0.05, 0.0, 0.02];
    let baked_offset = sensor_world_position_m(
        [0.0; 3],
        Some(body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg(baked_heading_deg, 0.0, 0.0)),
        body_offset,
    );
    let enabled = ReportedPositionFixPolicy {
        enabled: true,
        ..ReportedPositionFixPolicy::default()
    };
    for placement_source in [
        NodePlacementSource::OperatorOverride,
        NodePlacementSource::StationaryEstimate,
    ] {
        let mut state = pushed_state(Some(placement(
            placement_source,
            Some(1.0),
            Some(override_orientation),
            true,
        )))
        .with_reported_position_fix_policy(enabled);
        let orientation = placed_orientation(
            state.resolve_node_placement(NODE_ID, Some(&fix_with_baked_heading(baked_heading_deg))),
        );
        let world = sensor_world_position_m([0.0; 3], orientation, baked_offset);
        let expected = sensor_world_position_m([0.0; 3], Some(override_orientation), body_offset);
        for axis in 0..3 {
            assert!((world[axis] - expected[axis]).abs() < 1e-12, "{world:?} vs {expected:?}");
        }
    }
}

#[test]
fn orientation_only_override_also_derotates() {
    let override_orientation = body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg(-45.0, 0.0, 0.0);
    let mut placement = placement(
        NodePlacementSource::OperatorOverride,
        None,
        Some(override_orientation),
        true,
    );
    placement.position_m = None;
    let mut state = pushed_state(Some(placement)).with_reported_position_fix_policy(
        ReportedPositionFixPolicy {
            enabled: true,
            ..ReportedPositionFixPolicy::default()
        },
    );
    let orientation =
        placed_orientation(state.resolve_node_placement(NODE_ID, Some(&fix_with_baked_heading(90.0))));
    assert_eq!(
        orientation,
        Some(compose_body_to_world_quaternions_wxyz(
            override_orientation,
            baked_heading_derotation_quaternion_wxyz(90.0)
        ))
    );
}

#[test]
fn an_identity_orientation_override_is_not_read_as_no_orientation() {
    let baked_heading_deg = 120.5;
    let reported_orientation = body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg(0.0, 0.0, 180.0);
    let enabled = ReportedPositionFixPolicy { enabled: true, ..ReportedPositionFixPolicy::default() };
    for (position_m, baked) in [(None, false), (None, true), (Some([1.0, 2.0, 3.0]), true)] {
        let mut identity_override = placement(NodePlacementSource::OperatorOverride, None, None, true);
        identity_override.position_m = position_m;
        let mut state = pushed_state(Some(identity_override)).with_reported_position_fix_policy(enabled);
        let mut fix = fix_with_baked_heading(baked_heading_deg);
        fix.reported_body_to_world_quaternion_wxyz = Some(reported_orientation);
        if !baked {
            fix.position_fix_section.as_mut().unwrap().baked_heading_deg = None;
        }
        let expected = if baked { baked_heading_derotation_quaternion_wxyz(baked_heading_deg) } else { [1.0, 0.0, 0.0, 0.0] };
        let orientation = placed_orientation(state.resolve_node_placement(NODE_ID, Some(&fix)));
        assert_eq!(orientation, Some(expected), "position {position_m:?} baked {baked}");
    }
}

#[test]
fn baked_heading_is_kept_without_an_override_flag_or_with_the_policy_off() {
    let reported_orientation = body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg(30.0, 0.0, 0.0);
    let fix = fix_with_baked_heading(120.5);
    let cases = [
        (true, false), // orientation is the node's own report, not an override
        (false, true), // policy off: legacy behaviour
    ];
    for (enabled, operator_orientation_override) in cases {
        let mut state = pushed_state(Some(placement(
            NodePlacementSource::StationaryEstimate,
            Some(1.0),
            Some(reported_orientation),
            operator_orientation_override,
        )))
        .with_reported_position_fix_policy(ReportedPositionFixPolicy {
            enabled,
            ..ReportedPositionFixPolicy::default()
        });
        assert_eq!(
            placed_orientation(state.resolve_node_placement(NODE_ID, Some(&fix))),
            Some(reported_orientation)
        );
    }
}

#[test]
fn a_geometry_push_keeps_the_policy() {
    let policy = ReportedPositionFixPolicy {
        enabled: true,
        gps_uere_m: 3.0,
        stationary_position_std_floor_m: 0.7,
    };
    let mut state = SiteGeometryState::default().with_reported_position_fix_policy(policy);
    state
        .apply_push(SiteGeometryPush {
            node_temperature_overrides_c: BTreeMap::new(),
            site_frame_id: "site-4i".to_string(),
            geometry_push_revision: 2,
            site_origin: SITE_ORIGIN,
            projection: CoordinateProjection::FlatWgs84Series,
            node_placements: BTreeMap::new(),
        })
        .unwrap();
    assert_eq!(state.reported_position_fix_policy(), policy);
}

#[test]
fn decoder_field_names_of_the_frame_section_fixture_parse() {
    let fixture: Value = serde_json::from_str(FRAME_SECTION_CASES_JSON).unwrap();
    let mut parsed = 0;
    for case in fixture["cases"].as_array().unwrap() {
        for frame in case["frames"].as_array().unwrap() {
            let raw_section = &frame["position_fix"];
            if raw_section.is_null() {
                continue;
            }
            let node = json!({"metadata": {POSITION_FIX_NODE_CONTEXT_KEY: raw_section}});
            let section = position_fix_section_from_node_context(&node).unwrap();
            assert_eq!(section.latitude_deg, raw_section["latitude_deg"].as_f64());
            assert_eq!(section.hdop, raw_section["hdop"].as_f64());
            assert_eq!(section.baked_heading_deg, raw_section["baked_heading_deg"].as_f64());
            assert_eq!(
                section.satellites_used,
                raw_section["satellites_used"].as_u64().map(|value| value as u8)
            );
            assert_eq!(section.has_fix(), !raw_section["latitude_deg"].is_null());
            parsed += 1;
        }
    }
    assert!(parsed >= 4, "fixture position_fix sections parsed: {parsed}");
}

#[test]
fn a_malformed_section_is_ignored_and_the_header_still_places_the_node() {
    let node = json!({
        "position_geo": {"lat": 47.62, "lon": -122.35, "alt_m": 40.0},
        "metadata": {"gps": {"position_source": "gps_nmea_uart"},
                     POSITION_FIX_NODE_CONTEXT_KEY: {"latitude_deg": "north"}},
    });
    let fix = reported_node_fix_from_node_context(&node).unwrap();
    assert_eq!(fix.position_fix_section, None);
    let policy = ReportedPositionFixPolicy {
        enabled: true,
        ..ReportedPositionFixPolicy::default()
    };
    assert!(effective_reported_fix(&fix, &policy).is_some());
}

fn fixture_payload_bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).unwrap())
        .collect()
}

/// End to end (mirrors `tests/test_reported_position_fix_end_to_end.py`): real
/// firmware bytes -> envelope node JSON -> node-context parse -> placement
/// policy, so the decoder's metadata key and the policy's key cannot drift.
#[test]
fn firmware_fixture_frames_reach_the_placement_policy() {
    let fixture: Value = serde_json::from_str(FRAME_SECTION_CASES_JSON).unwrap();
    let policy = ReportedPositionFixPolicy {
        enabled: true,
        ..ReportedPositionFixPolicy::default()
    };
    let mut cases_with_fix = 0;
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let Some(expected_fix) = case["frames"]
            .as_array()
            .unwrap()
            .iter()
            .map(|frame| &frame["position_fix"])
            .find(|fix| !fix.is_null())
        else {
            continue;
        };
        cases_with_fix += 1;
        let payload = fixture_payload_bytes(case["payload_hex"].as_str().unwrap());
        let node = crate::envelope::extract_binary_node_json(&payload).expect("node json");
        let fix = reported_node_fix_from_node_context(&node).expect("node fix");
        assert!(
            fix.position_fix_section.is_some(),
            "{name}: the policy did not see the decoder's section"
        );
        let effective = effective_reported_fix(&fix, &policy);
        match expected_fix["latitude_deg"].as_f64() {
            None => assert!(
                effective.is_none(),
                "{name}: a no-fix section must leave the node unplaced"
            ),
            Some(expected_lat) => {
                let effective = effective.expect("placed");
                assert!((effective.lat_deg - expected_lat).abs() < 1e-12, "{name}");
                let expected_lon = expected_fix["longitude_deg"].as_f64().unwrap();
                assert!((effective.lon_deg - expected_lon).abs() < 1e-12, "{name}");
                let expected_sigma_m = expected_fix["horizontal_accuracy_m"]
                    .as_f64()
                    .unwrap_or(0.0)
                    .max(expected_fix["hdop"].as_f64().unwrap() * policy.gps_uere_m);
                let sigma_m = effective.reported_accuracy_m.expect("sigma");
                assert!(
                    (sigma_m - expected_sigma_m).abs() < 1e-5,
                    "{name}: sigma {sigma_m}"
                );
            }
        }
    }
    assert!(
        cases_with_fix >= 4,
        "fixture cases with a section: {cases_with_fix}"
    );
}

/// Python `test_a_corrupt_fix_is_no_fix_and_never_fails_the_frame`: a fix
/// outside the globe, or a non-finite one (the decoder JSON nulls it), leaves
/// the node unplaced by the section instead of failing the frame.
#[test]
fn a_corrupt_section_fix_is_no_fix() {
    let header = json!({"lat": 47.62, "lon": -122.35, "alt_m": 40.0, "position_source": "gps_nmea_uart"});
    let policy = ReportedPositionFixPolicy {
        enabled: true,
        ..ReportedPositionFixPolicy::default()
    };
    let out_of_range = json!({"latitude_deg": 91.5, "longitude_deg": -122.35});
    let fix = reported_node_fix_from_node_context(&node_context(&header, &out_of_range)).unwrap();
    assert_eq!(effective_reported_fix(&fix, &policy), None);

    let decoded = minimappr_core::binary_frame_sections::ReportedPositionFix {
        flags: minimappr_core::binary_frame_sections::POSITION_FIX_HAS_FIX_FLAG,
        latitude_deg: Some(47.62),
        longitude_deg: Some(f64::NAN),
        altitude_msl_m: None,
        hdop: None,
        horizontal_accuracy_m: None,
        satellites_used: None,
        gga_fix_quality: None,
        baked_heading_deg: None,
    };
    let fix =
        reported_node_fix_from_node_context(&node_context(&header, &decoded.to_json())).unwrap();
    let section = fix.position_fix_section.as_ref().expect("section kept");
    assert!(!section.has_fix());
    assert_eq!(effective_reported_fix(&fix, &policy), None);
}

#[test]
fn operator_offsets_are_not_derotated_by_the_baked_heading() {
    // Operator offsets replace the baked ones (Python effective_node_spec):
    // the override rotation applies to them as entered.
    let override_orientation = body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg(30.0, 0.0, 0.0);
    let mut placement = placement(
        NodePlacementSource::OperatorOverride,
        Some(1.0),
        Some(override_orientation),
        true,
    );
    placement.sensor_offsets_m = Some(vec![[0.05, 0.0, 0.02]]);
    let mut state = pushed_state(Some(placement)).with_reported_position_fix_policy(
        ReportedPositionFixPolicy {
            enabled: true,
            ..ReportedPositionFixPolicy::default()
        },
    );
    let fix = fix_with_baked_heading(120.5);
    let orientation =
        placed_orientation(state.resolve_node_placement_for_channels(NODE_ID, Some(&fix), Some(1)));
    assert_eq!(orientation, Some(override_orientation));
    // Decided per solve: a packet whose channel count no longer matches the
    // pushed offsets keeps its baked offsets, so the heading is undone again.
    for channel_count in [Some(2), None] {
        let orientation = placed_orientation(state.resolve_node_placement_for_channels(
            NODE_ID,
            Some(&fix),
            channel_count,
        ));
        assert_ne!(orientation, Some(override_orientation), "{channel_count:?}");
    }
}
