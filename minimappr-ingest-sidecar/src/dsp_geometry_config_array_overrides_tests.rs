use super::*;
use minimappr_core::localization_sensor_entry::{
    CoordinateProjection, GeodeticOrigin, NodePlacementSource, SiteGeometryPush,
};

fn placement() -> NodePlacement {
    NodePlacement {
        position_m: None,
        position_std_m: None,
        placement_source: NodePlacementSource::OperatorOverride,
        body_to_world_quaternion_wxyz: None,
        operator_orientation_override: false,
        sensor_offsets_m: None,
        sensor_polarity: None,
    }
}

fn pushed(placement: NodePlacement) -> Result<SiteGeometryState, super::super::SiteGeometryError> {
    SiteGeometryState::from_push(SiteGeometryPush {
        site_frame_id: "site".to_string(),
        geometry_push_revision: 1,
        site_origin: GeodeticOrigin { lat: 45.0, lon: -93.0, alt_m: 0.0 },
        projection: CoordinateProjection::FlatWgs84Series,
        node_placements: [("n".to_string(), placement)].into_iter().collect(),
    })
}

#[test]
fn a_placement_without_array_overrides_serialises_as_before() {
    let wire = serde_json::to_value(NodePlacement {
        position_m: Some([1.0, 2.0, 3.0]),
        ..placement()
    })
    .unwrap();
    assert_eq!(
        wire,
        serde_json::json!({"position_m": [1.0, 2.0, 3.0], "placement_source": "operator_override"})
    );
}

#[test]
fn an_array_override_alone_is_a_valid_placement() {
    let state = pushed(NodePlacement {
        sensor_polarity: Some(vec![1, -1]),
        ..placement()
    })
    .unwrap();
    assert_eq!(state.sensor_polarity_signs("n", 2), Some(&[1_i8, -1][..]));
    assert_eq!(state.sensor_polarity_signs("n", 3), None);
    assert_eq!(state.sensor_polarity_signs("other", 2), None);
    assert!(pushed(placement()).is_err());
}

#[test]
fn malformed_array_overrides_are_refused() {
    for invalid in [
        NodePlacement { sensor_polarity: Some(vec![1, 0]), ..placement() },
        NodePlacement { sensor_polarity: Some(vec![]), ..placement() },
        NodePlacement { sensor_offsets_m: Some(vec![]), ..placement() },
        NodePlacement { sensor_offsets_m: Some(vec![[f64::NAN, 0.0, 0.0]]), ..placement() },
    ] {
        assert!(pushed(invalid.clone()).is_err(), "{invalid:?}");
    }
}

#[test]
fn operator_offsets_are_looked_up_by_channel_count() {
    let offsets = vec![[0.01, 0.0, 0.0], [-0.01, 0.0, 0.0]];
    let state = pushed(NodePlacement { sensor_offsets_m: Some(offsets.clone()), ..placement() }).unwrap();
    assert_eq!(state.operator_sensor_offsets_m("n", 2), Some(offsets.as_slice()));
    assert_eq!(state.operator_sensor_offsets_m("n", 4), None);
    let patched = node_with_operator_sensor_offsets(
        Some(&serde_json::json!({"sensor_offsets_m": [[9.0, 9.0, 9.0]], "position_geo": {"lat": 1.0}})),
        &offsets,
    );
    assert_eq!(patched["sensor_offsets_m"], serde_json::json!(offsets));
    assert_eq!(patched["position_geo"]["lat"], 1.0);
}

#[test]
fn polarity_negates_only_inverted_channels() {
    let mut channels = vec![vec![0.5_f32, -0.25], vec![0.5, -0.25], vec![0.125, 0.0]];
    apply_sensor_polarity(&mut channels, &[1, -1, 1]);
    assert_eq!(channels, vec![vec![0.5, -0.25], vec![-0.5, 0.25], vec![0.125, 0.0]]);
}
