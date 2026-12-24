//! Per-node array validation, run before any cluster routing: a node is
//! judged on its OWN body offsets and channel count, never on the size of the
//! cluster it is about to join (the old gate compared a 5-mic planar node with
//! the whole cluster's sensor list and dropped it from every mixed cluster).

use super::*;
use crate::srp_phat::HalfSpace;
use minimappr_core::localization_sensor_entry::NodeMountHeight;

/// Largest mic array the spatial pipeline (SRP-PHAT / GCC-PHAT / render_mvdr)
/// runs on. Sirith Planar (5 mics) fits; anything larger takes the omni fallback.
pub(crate) const MAX_SPATIAL_CHANNELS: usize = 8;
/// Minimum out-of-collinearity span (metres) a >4-mic array needs before the
/// spatial pipeline can use it.
const SPATIAL_GEOMETRY_MIN_SPAN_M: f32 = 0.005;
/// Channel count of the legacy tetra path, whose geometry has firmware defaults.
const TETRA_CHANNEL_COUNT: usize = 4;
pub(crate) const LARGE_ARRAY_REASON_EXCEEDS_MAX_CHANNELS: &str =
    "array_exceeds_max_spatial_channels";
pub(crate) const LARGE_ARRAY_REASON_GEOMETRY_UNUSABLE: &str =
    "non_tetrahedral_array_geometry_unusable";

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ValidatedNodeArray {
    /// One body-frame offset per decoded channel, in channel order.
    pub(crate) body_offsets_m: Vec<[f32; 3]>,
    /// Coplanar array's world-up / world-down side; only applied to single-node solves.
    pub(crate) half_space: HalfSpace,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum NodeArrayGeometryVerdict {
    Usable(ValidatedNodeArray),
    /// A 2-3 channel node without offsets. It cannot run SRP on its own and
    /// cannot be placed in the automatic cluster; an explicit cluster that
    /// lists its channels still positions it.
    UnusableSmallArray,
    /// >4 channels with too many mics or missing / collinear offsets. Skips
    /// the rolling buffers entirely (omni render of the newest segment).
    LargeArrayOmniFallback {
        reason: &'static str,
    },
}

#[cfg(test)]
pub(crate) fn validate_node_array_geometry(
    node: Option<&serde_json::Value>,
    channel_count: usize,
) -> NodeArrayGeometryVerdict {
    validate_node_array_geometry_with_overrides(node, channel_count, NodeArrayOverrides::default(), HalfSpace::Upper)
}

/// What the operator's pushed placement says about a node's own array.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NodeArrayOverrides<'a> {
    /// Body offsets that stand in for the packet's (already count-checked).
    pub(crate) sensor_offsets_m: Option<&'a [[f64; 3]]>,
    pub(crate) mount_height: Option<NodeMountHeight>,
}

/// As [`validate_node_array_geometry`], with the operator's `overrides`
/// applied, so the gate judges the array the solve will use.
/// `planar_half_space_default` is `localization_planar_half_space`.
pub(crate) fn validate_node_array_geometry_with_overrides(
    node: Option<&serde_json::Value>,
    channel_count: usize,
    overrides: NodeArrayOverrides<'_>,
    planar_half_space_default: HalfSpace,
) -> NodeArrayGeometryVerdict {
    if channel_count > MAX_SPATIAL_CHANNELS {
        return NodeArrayGeometryVerdict::LargeArrayOmniFallback {
            reason: LARGE_ARRAY_REASON_EXCEEDS_MAX_CHANNELS,
        };
    }
    let body_offsets_m = match overrides.sensor_offsets_m {
        Some(offsets_m) => offsets_m.iter().map(|offset| offset.map(|axis| axis as f32)).collect(),
        None => node_body_offsets_for_channel_count(node, channel_count),
    };
    let usable = body_offsets_m.len() == channel_count
        && (channel_count <= TETRA_CHANNEL_COUNT
            || crate::dsp_math::array_spans_at_least_2d(
                &body_offsets_m,
                SPATIAL_GEOMETRY_MIN_SPAN_M,
            ));
    match (usable, channel_count > TETRA_CHANNEL_COUNT) {
        (true, _) => NodeArrayGeometryVerdict::Usable(ValidatedNodeArray {
            body_offsets_m,
            half_space: node_half_space(node, overrides.mount_height, planar_half_space_default),
        }),
        (false, true) => NodeArrayGeometryVerdict::LargeArrayOmniFallback {
            reason: LARGE_ARRAY_REASON_GEOMETRY_UNUSABLE,
        },
        (false, false) => NodeArrayGeometryVerdict::UnusableSmallArray,
    }
}

/// `node.sensor_offsets_m` (first `channel_count` entries) when it covers every
/// channel; otherwise the firmware defaults for tetra (4) and point (1) nodes;
/// otherwise empty (unusable).
fn node_body_offsets_for_channel_count(
    node: Option<&serde_json::Value>,
    channel_count: usize,
) -> Vec<[f32; 3]> {
    let declared = node
        .and_then(|node| node.get("sensor_offsets_m"))
        .and_then(serde_json::Value::as_array)
        .and_then(|values| {
            values
                .iter()
                .take(channel_count)
                .map(|value| {
                    let axes = value.as_array()?;
                    if axes.len() < 3 {
                        return None;
                    }
                    Some([
                        axes[0].as_f64()? as f32,
                        axes[1].as_f64()? as f32,
                        axes[2].as_f64()? as f32,
                    ])
                })
                .collect::<Option<Vec<_>>>()
        });
    match declared {
        Some(offsets) if offsets.len() == channel_count => offsets,
        _ if channel_count == SIRITH_MIC_POSITIONS_M.len() => SIRITH_MIC_POSITIONS_M.to_vec(),
        _ if channel_count == 1 => vec![[0.0, 0.0, 0.0]],
        _ => Vec::new(),
    }
}

/// Precedence, as Python's `core/planar_half_space.py`: the operator's placement
/// (a `sirith_planar` node only), `node.half_space` ("upper" | "lower" | "none";
/// firmware packets never send it), then `planar_half_space_default` for a
/// `sirith_planar` node and no constraint for any other.
fn node_half_space(
    node: Option<&serde_json::Value>,
    mount_height: Option<NodeMountHeight>,
    planar_half_space_default: HalfSpace,
) -> HalfSpace {
    let Some(node) = node else {
        return HalfSpace::None;
    };
    let is_planar_node =
        node.get("node_type").and_then(serde_json::Value::as_str) == Some(SIRITH_PLANAR_NODE_TYPE);
    if let Some(mount_height) = mount_height.filter(|_| is_planar_node) {
        return match mount_height {
            NodeMountHeight::NearGround => HalfSpace::Upper,
            NodeMountHeight::Elevated => HalfSpace::Lower,
        };
    }
    if let Some(declared) = node.get("half_space").and_then(serde_json::Value::as_str) {
        return HalfSpace::from_wire_str(declared);
    }
    if is_planar_node {
        planar_half_space_default
    } else {
        HalfSpace::None
    }
}

/// `node.node_type` of the 5-mic PDM planar board (`envelope.rs` code 4).
const SIRITH_PLANAR_NODE_TYPE: &str = "sirith_planar";

#[cfg(test)]
mod tests {
    use super::*;
    use minimappr_core::sirith_array_geometry::SIRITH_PLANAR_MIC_OFFSETS_M;

    #[test]
    fn planar_node_is_validated_against_its_own_five_offsets() {
        let node = serde_json::json!({
            "sensor_offsets_m": SIRITH_PLANAR_MIC_OFFSETS_M,
            "half_space": "upper"
        });
        let NodeArrayGeometryVerdict::Usable(array) = validate_node_array_geometry(Some(&node), 5)
        else {
            panic!("planar offsets are a valid 2-D array");
        };
        assert_eq!(array.body_offsets_m, SIRITH_PLANAR_MIC_OFFSETS_M.to_vec());
        assert_eq!(array.half_space, HalfSpace::Upper);
    }

    #[test]
    fn tetra_and_point_nodes_fall_back_to_firmware_geometry() {
        assert_eq!(
            validate_node_array_geometry(None, 4),
            NodeArrayGeometryVerdict::Usable(ValidatedNodeArray {
                body_offsets_m: SIRITH_MIC_POSITIONS_M.to_vec(),
                half_space: HalfSpace::None,
            })
        );
        assert_eq!(
            validate_node_array_geometry(None, 1),
            NodeArrayGeometryVerdict::Usable(ValidatedNodeArray {
                body_offsets_m: vec![[0.0, 0.0, 0.0]],
                half_space: HalfSpace::None,
            })
        );
        assert_eq!(
            validate_node_array_geometry(None, 2),
            NodeArrayGeometryVerdict::UnusableSmallArray
        );
    }

    #[test]
    fn large_arrays_without_usable_offsets_take_the_omni_fallback() {
        assert_eq!(
            validate_node_array_geometry(None, 5),
            NodeArrayGeometryVerdict::LargeArrayOmniFallback {
                reason: LARGE_ARRAY_REASON_GEOMETRY_UNUSABLE
            }
        );
        let collinear = serde_json::json!({
            "sensor_offsets_m": [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0],
                                 [0.03, 0.0, 0.0], [0.04, 0.0, 0.0]]
        });
        assert_eq!(
            validate_node_array_geometry(Some(&collinear), 5),
            NodeArrayGeometryVerdict::LargeArrayOmniFallback {
                reason: LARGE_ARRAY_REASON_GEOMETRY_UNUSABLE
            }
        );
        assert_eq!(
            validate_node_array_geometry(None, MAX_SPATIAL_CHANNELS + 1),
            NodeArrayGeometryVerdict::LargeArrayOmniFallback {
                reason: LARGE_ARRAY_REASON_EXCEEDS_MAX_CHANNELS
            }
        );
    }

    #[test]
    fn undeclared_planar_node_takes_the_configured_half_space() {
        let planar = |half_space: Option<&str>| {
            let mut node = serde_json::json!({
                "node_type": "sirith_planar",
                "sensor_offsets_m": SIRITH_PLANAR_MIC_OFFSETS_M,
            });
            if let Some(half_space) = half_space {
                node["half_space"] = half_space.into();
            }
            node
        };
        let half_space = |node: &serde_json::Value, default: HalfSpace| {
            match validate_node_array_geometry_with_overrides(Some(node), 5, NodeArrayOverrides::default(), default) {
                NodeArrayGeometryVerdict::Usable(array) => array.half_space,
                other => panic!("planar node unusable: {other:?}"),
            }
        };
        assert_eq!(half_space(&planar(None), HalfSpace::Upper), HalfSpace::Upper);
        assert_eq!(half_space(&planar(None), HalfSpace::Lower), HalfSpace::Lower);
        assert_eq!(half_space(&planar(Some("none")), HalfSpace::Lower), HalfSpace::None);
        assert_eq!(half_space(&planar(Some("lower")), HalfSpace::Upper), HalfSpace::Lower);
        let tetra = serde_json::json!({ "node_type": "sirith_tetra" });
        match validate_node_array_geometry_with_overrides(Some(&tetra), 4, NodeArrayOverrides::default(), HalfSpace::Upper) {
            NodeArrayGeometryVerdict::Usable(array) => assert_eq!(array.half_space, HalfSpace::None),
            other => panic!("tetra unusable: {other:?}"),
        }
    }

    #[test]
    fn operator_placement_wins_over_the_packet_and_the_default_on_planar_nodes_only() {
        use NodeMountHeight::{Elevated, NearGround};
        let half_space = |node_type: &str, declared: Option<&str>, mount_height, default| {
            let mut node = serde_json::json!({
                "node_type": node_type,
                "sensor_offsets_m": SIRITH_PLANAR_MIC_OFFSETS_M,
            });
            if let Some(declared) = declared {
                node["half_space"] = declared.into();
            }
            let overrides = NodeArrayOverrides { sensor_offsets_m: None, mount_height };
            match validate_node_array_geometry_with_overrides(Some(&node), 5, overrides, default) {
                NodeArrayGeometryVerdict::Usable(array) => array.half_space,
                other => panic!("array unusable: {other:?}"),
            }
        };
        for default in [HalfSpace::Upper, HalfSpace::Lower, HalfSpace::None] {
            for declared in [None, Some("upper"), Some("lower"), Some("none")] {
                assert_eq!(half_space("sirith_planar", declared, Some(NearGround), default), HalfSpace::Upper);
                assert_eq!(half_space("sirith_planar", declared, Some(Elevated), default), HalfSpace::Lower);
            }
            assert_eq!(half_space("sirith_planar", None, None, default), default);
            assert_eq!(half_space("array", None, Some(Elevated), default), HalfSpace::None);
        }
    }
}
