//! Site geometry the sidecar solves in: Python's pushed snapshot
//! (`POST /api/v1/dsp/geometry`, `MINIMAPPR_SITE_GEOMETRY_JSON`) or, before
//! any push, an automatic ENU frame anchored at the first trusted GPS fix.
//!
//! Placement precedence per node: pushed placement (operator override, then
//! stationary estimate) > trusted GPS > untrusted. With
//! `reported_position_fix_enabled`, a packet's `0x0080 position_fix` section
//! decides what "trusted GPS" is ([`reported_position_fix`]).
//! Pushed placements carry Python's filtered stationary estimate or an
//! operator entry, so raw per-packet GPS jitter only reaches a solve for nodes
//! Python has not placed. Both frames use the projection Python's
//! `LocalCoordinateFrame` uses (`minimappr_core::site_frame_projection`).

use std::sync::Arc;

use minimappr_core::localization_sensor_entry::{
    CoordinateFrameKind, CoordinateProjection, GeodeticOrigin, NodePlacement, NodePlacementSource,
    SensorPositionSource, SiteGeometryPush, SiteGeometryPushAcknowledgement, SolveCoordinateFrame, SolveExclusionReason,
};
use minimappr_core::node_temperature_override::{
    solve_temperature_override_c, NODE_OVERRIDE_TEMPERATURE_MAX_C, NODE_OVERRIDE_TEMPERATURE_MIN_C,
};
use minimappr_core::sensor_world_position::body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg;
use minimappr_core::site_frame_projection::LocalEnuProjector;

#[path = "reported_position_fix.rs"]
pub mod reported_position_fix;
#[path = "dsp_geometry_push_validation.rs"]
mod push_validation;
pub use push_validation::validate_site_geometry_push;

#[path = "dsp_geometry_config_array_overrides.rs"]
pub mod array_overrides;

use reported_position_fix::{
    baked_heading_derotation_quaternion_wxyz, compose_body_to_world_quaternions_wxyz,
    effective_fix_from_section, floored_stationary_position_std_m,
    position_fix_section_from_node_context, EffectiveReportedFix, ReportedPositionFixPolicy,
    ReportedPositionFixSection,
};

/// Python `cross_node_beamform._UNTRUSTED_POSITION_SOURCES`: firmware or
/// config pseudo-positions that cannot form a cross-node baseline.
const UNTRUSTED_REPORTED_POSITION_SOURCES: [&str; 3] =
    ["gps_fallback", "static", "fallback_static"];

/// A node's own position report from its packet's `node_context.node`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReportedNodeFix {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub alt_m: f64,
    /// `ReportedGps` or `FallbackStatic`; any other value is treated as untrusted.
    pub position_source: SensorPositionSource,
    pub reported_accuracy_m: Option<f64>,
    /// The node's reported orientation, used only when no placement is pushed
    /// (a pushed placement's own rotation always wins, absent = identity).
    pub reported_body_to_world_quaternion_wxyz: Option<[f64; 4]>,
    /// The packet's `0x0080 position_fix` section; acted on only with the policy on.
    pub position_fix_section: Option<ReportedPositionFixSection>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum NodePlacementResolution {
    Placed {
        /// Node origin in the frame of [`SiteGeometryState::coordinate_frame`].
        position_m: [f64; 3],
        /// 1-sigma; `None` when nothing states one (GPS without accuracy).
        position_std_m: Option<f64>,
        position_source: SensorPositionSource,
        body_to_world_quaternion_wxyz: Option<[f64; 4]>,
    },
    Untrusted {
        reason: SolveExclusionReason,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum SiteGeometryError {
    EmptySiteFrameId,
    InvalidSiteOrigin {
        detail: String,
    },
    InvalidNodePlacement {
        node_id: String,
        detail: String,
    },
    InvalidNodeTemperatureOverride {
        node_id: String,
        temperature_c: f64,
    },
    StaleGeometryPushRevision {
        pushed_revision: u64,
        applied_revision: u64,
    },
}

impl std::fmt::Display for SiteGeometryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptySiteFrameId => write!(formatter, "site_frame_id must not be empty"),
            Self::InvalidSiteOrigin { detail } => write!(formatter, "site_origin: {detail}"),
            Self::InvalidNodePlacement { node_id, detail } => {
                write!(formatter, "node_placements[{node_id:?}]: {detail}")
            }
            Self::InvalidNodeTemperatureOverride { node_id, temperature_c } => write!(
                formatter,
                "node_temperature_overrides_c[{node_id:?}] must be finite within \
                 [{NODE_OVERRIDE_TEMPERATURE_MIN_C}, {NODE_OVERRIDE_TEMPERATURE_MAX_C}] (got {temperature_c})"
            ),
            Self::StaleGeometryPushRevision {
                pushed_revision,
                applied_revision,
            } => write!(
                formatter,
                "geometry_push_revision {pushed_revision} is older than the applied revision {applied_revision}"
            ),
        }
    }
}

impl std::error::Error for SiteGeometryError {}

#[derive(Clone, Debug)]
pub struct SiteGeometryState {
    frame: SiteGeometryFrame,
    /// Survives geometry pushes: it is process configuration, not geometry.
    reported_position_fix_policy: ReportedPositionFixPolicy,
}

#[derive(Clone, Debug)]
enum SiteGeometryFrame {
    Automatic {
        projection: CoordinateProjection,
        /// Set by the first trusted GPS fix and kept for the process lifetime,
        /// so positions already handed out never shift underneath a buffer.
        adopted_origin: Option<LocalEnuProjector>,
    },
    Pushed {
        push: Arc<SiteGeometryPush>,
        projector: LocalEnuProjector,
    },
}

impl Default for SiteGeometryState {
    /// Python's `LocalCoordinateFrame` defaults to `mode="flat"`.
    fn default() -> Self {
        Self::automatic(CoordinateProjection::FlatWgs84Series)
    }
}

impl SiteGeometryState {
    pub fn automatic(projection: CoordinateProjection) -> Self {
        Self {
            frame: SiteGeometryFrame::Automatic {
                projection,
                adopted_origin: None,
            },
            reported_position_fix_policy: ReportedPositionFixPolicy::default(),
        }
    }

    pub fn with_reported_position_fix_policy(mut self, policy: ReportedPositionFixPolicy) -> Self {
        self.reported_position_fix_policy = policy;
        self
    }

    pub fn reported_position_fix_policy(&self) -> ReportedPositionFixPolicy {
        self.reported_position_fix_policy
    }

    pub fn from_push(push: SiteGeometryPush) -> Result<Self, SiteGeometryError> {
        validate_site_geometry_push(&push)?;
        let projector = LocalEnuProjector::new(push.site_origin, push.projection);
        Ok(Self {
            frame: SiteGeometryFrame::Pushed {
                push: Arc::new(push),
                projector,
            },
            reported_position_fix_policy: ReportedPositionFixPolicy::default(),
        })
    }

    /// Full-snapshot replace. An equal revision is accepted (idempotent
    /// re-push); a lower one is refused so a delayed request cannot roll the
    /// geometry back.
    pub fn apply_push(
        &mut self,
        push: SiteGeometryPush,
    ) -> Result<SiteGeometryPushAcknowledgement, SiteGeometryError> {
        if let Some(applied_revision) = self.geometry_push_revision() {
            if push.geometry_push_revision < applied_revision {
                return Err(SiteGeometryError::StaleGeometryPushRevision {
                    pushed_revision: push.geometry_push_revision,
                    applied_revision,
                });
            }
        }
        let policy = self.reported_position_fix_policy;
        *self = Self::from_push(push)?.with_reported_position_fix_policy(policy);
        Ok(self
            .acknowledgement()
            .expect("a pushed frame always has an acknowledgement"))
    }

    /// The revision now in effect, as a push reply; `None` before any push.
    pub fn acknowledgement(&self) -> Option<SiteGeometryPushAcknowledgement> {
        match &self.frame {
            SiteGeometryFrame::Automatic { .. } => None,
            SiteGeometryFrame::Pushed { push, .. } => Some(SiteGeometryPushAcknowledgement {
                site_frame_id: push.site_frame_id.clone(),
                applied_geometry_push_revision: push.geometry_push_revision,
                node_placement_count: push.node_placements.len(),
            }),
        }
    }

    pub fn coordinate_frame(&self) -> SolveCoordinateFrame {
        match &self.frame {
            SiteGeometryFrame::Automatic { adopted_origin, .. } => SolveCoordinateFrame {
                frame_id: None,
                kind: CoordinateFrameKind::SidecarAutomaticEnu,
                origin: adopted_origin.map(|projector| projector.origin()),
                projection: adopted_origin.map(|projector| projector.projection()),
            },
            SiteGeometryFrame::Pushed { push, projector } => SolveCoordinateFrame {
                frame_id: Some(push.site_frame_id.clone()),
                kind: CoordinateFrameKind::SiteEnu,
                origin: Some(projector.origin()),
                projection: Some(projector.projection()),
            },
        }
    }

    /// The pushed per-node air temperature override for a solve over these
    /// sensors' nodes (`minimappr_core::node_temperature_override`); `None`
    /// before any push, or when the rule keeps the environment's reading.
    pub fn solve_temperature_override_c<'a>(
        &self,
        sensor_node_ids: impl IntoIterator<Item = &'a str>,
    ) -> Option<f64> {
        let SiteGeometryFrame::Pushed { push, .. } = &self.frame else {
            return None;
        };
        solve_temperature_override_c(sensor_node_ids.into_iter().map(Some), &push.node_temperature_overrides_c)
    }

    pub fn geometry_push_revision(&self) -> Option<u64> {
        match &self.frame {
            SiteGeometryFrame::Automatic { .. } => None,
            SiteGeometryFrame::Pushed { push, .. } => Some(push.geometry_push_revision),
        }
    }

    /// [`Self::resolve_node_placement_for_channels`] for a node whose
    /// channel count is unknown: no operator offsets apply to it.
    #[cfg(test)]
    pub fn resolve_node_placement(
        &mut self,
        node_id: &str,
        reported_fix: Option<&ReportedNodeFix>,
    ) -> NodePlacementResolution {
        self.resolve_node_placement_for_channels(node_id, reported_fix, None)
    }

    /// `&mut` because automatic mode adopts the first trusted GPS fix as origin.
    /// `channel_count` (the packet's) decides, per solve, whether pushed
    /// operator offsets apply, and so whether a baked heading is undone.
    pub fn resolve_node_placement_for_channels(
        &mut self,
        node_id: &str,
        reported_fix: Option<&ReportedNodeFix>,
        channel_count: Option<usize>,
    ) -> NodePlacementResolution {
        let policy = self.reported_position_fix_policy;
        // Same count rule as the offsets themselves: offsets that do not
        // apply leave the firmware's baked ones, which must be derotated.
        let operator_offsets_apply = channel_count.is_some_and(|channel_count| {
            self.operator_sensor_offsets_m(node_id, channel_count).is_some()
        });
        let mut pushed_orientation_only = None;
        if let SiteGeometryFrame::Pushed { push, .. } = &self.frame {
            if let Some(placement) = push.node_placements.get(node_id) {
                let orientation = pushed_orientation_without_baked_heading(
                    placement,
                    operator_offsets_apply,
                    reported_fix,
                    &policy,
                );
                match placement.position_m {
                    Some(position_m) => {
                        let position_std_m = match placement.placement_source {
                            NodePlacementSource::StationaryEstimate => {
                                floored_stationary_position_std_m(placement.position_std_m, &policy)
                            }
                            NodePlacementSource::OperatorOverride => placement.position_std_m,
                        };
                        return NodePlacementResolution::Placed {
                            position_m,
                            position_std_m,
                            position_source: placement.placement_source.sensor_position_source(),
                            body_to_world_quaternion_wxyz: orientation,
                        };
                    }
                    // Orientation-only placement: the position falls through to GPS.
                    None => pushed_orientation_only = orientation,
                }
            }
        }
        self.resolve_reported_fix(reported_fix, pushed_orientation_only)
    }

    /// Raw GPS projected into the frame in effect. `pushed_orientation` (an
    /// orientation-only placement) wins over the node's reported orientation.
    fn resolve_reported_fix(
        &mut self,
        reported_fix: Option<&ReportedNodeFix>,
        pushed_orientation: Option<[f64; 4]>,
    ) -> NodePlacementResolution {
        // Two nodes at one built-in point cannot form a baseline, so a node
        // without a trusted fix stays node-local until Python places it.
        let policy = self.reported_position_fix_policy;
        let Some((fix, effective)) = reported_fix.and_then(|fix| {
            effective_reported_fix(fix, &policy).map(|effective| (fix, effective))
        }) else {
            return NodePlacementResolution::Untrusted {
                reason: SolveExclusionReason::NodePositionUntrustedNoOverride,
            };
        };
        let projector = match &mut self.frame {
            SiteGeometryFrame::Pushed { projector, .. } => *projector,
            SiteGeometryFrame::Automatic {
                projection,
                adopted_origin,
            } => *adopted_origin.get_or_insert_with(|| {
                LocalEnuProjector::new(
                    GeodeticOrigin {
                        lat: effective.lat_deg,
                        lon: effective.lon_deg,
                        alt_m: effective.alt_m,
                    },
                    *projection,
                )
            }),
        };
        NodePlacementResolution::Placed {
            position_m: projector.geodetic_to_local_enu_m(
                effective.lat_deg,
                effective.lon_deg,
                effective.alt_m,
            ),
            position_std_m: effective.reported_accuracy_m,
            position_source: SensorPositionSource::ReportedGps,
            body_to_world_quaternion_wxyz: pushed_orientation
                .or(fix.reported_body_to_world_quaternion_wxyz),
        }
    }
}

fn is_trusted_gps_fix(fix: &ReportedNodeFix) -> bool {
    fix.position_source == SensorPositionSource::ReportedGps
        && is_valid_geodetic_point(fix.lat_deg, fix.lon_deg, fix.alt_m)
}

/// The packet's own position after the policy: its section when on and
/// present (no fix = untrusted, whatever the header says), else the header.
pub fn effective_reported_fix(
    fix: &ReportedNodeFix,
    policy: &ReportedPositionFixPolicy,
) -> Option<EffectiveReportedFix> {
    if policy.enabled {
        if let Some(section) = &fix.position_fix_section {
            return effective_fix_from_section(section, fix.alt_m, policy).filter(|effective| {
                is_valid_geodetic_point(effective.lat_deg, effective.lon_deg, effective.alt_m)
            });
        }
    }
    is_trusted_gps_fix(fix).then_some(EffectiveReportedFix {
        lat_deg: fix.lat_deg,
        lon_deg: fix.lon_deg,
        alt_m: fix.alt_m,
        reported_accuracy_m: fix.reported_accuracy_m,
    })
}

/// A pushed operator orientation applied to offsets the firmware already
/// rotated by its baked heading would turn the array twice; composing the
/// inverse heading first leaves `R_override x body offset`. Operator offsets
/// replace the baked ones, so with them nothing is undone (Python
/// `effective_node_spec`).
fn pushed_orientation_without_baked_heading(
    placement: &NodePlacement,
    operator_sensor_offsets: bool,
    reported_fix: Option<&ReportedNodeFix>,
    policy: &ReportedPositionFixPolicy,
) -> Option<[f64; 4]> {
    let baked_heading_deg = reported_fix
        .and_then(|fix| fix.position_fix_section.as_ref())
        .and_then(|section| section.baked_heading_deg);
    let pushed_orientation = placement.pinned_body_to_world_quaternion_wxyz();
    match (pushed_orientation, baked_heading_deg) {
        (Some(orientation), Some(heading_deg))
            if policy.enabled && placement.operator_orientation_override && !operator_sensor_offsets =>
        {
            Some(compose_body_to_world_quaternions_wxyz(
                orientation,
                baked_heading_derotation_quaternion_wxyz(heading_deg),
            ))
        }
        _ => pushed_orientation,
    }
}

pub(crate) fn is_valid_geodetic_point(lat_deg: f64, lon_deg: f64, alt_m: f64) -> bool {
    lat_deg.is_finite()
        && lon_deg.is_finite()
        && alt_m.is_finite()
        && (-90.0..=90.0).contains(&lat_deg)
        && (-180.0..=180.0).contains(&lon_deg)
}

/// `node_context.node` as the ingest backend embeds it (`position_geo`,
/// `metadata.gps.position_source`, `orientation`). `None` without a usable
/// `position_geo`. A missing `position_source` counts as GPS: legacy payloads
/// omit it and the sidecar has always solved them on their GPS.
pub fn reported_node_fix_from_node_context(node: &serde_json::Value) -> Option<ReportedNodeFix> {
    let position = node.get("position_geo")?;
    let lat_deg = position.get("lat")?.as_f64()?;
    let lon_deg = position.get("lon")?.as_f64()?;
    let alt_m = position
        .get("alt_m")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    let reported_source = node
        .pointer("/metadata/gps/position_source")
        .and_then(serde_json::Value::as_str)
        .map(|source| source.trim().to_ascii_lowercase());
    let position_source = match reported_source.as_deref() {
        Some(source) if UNTRUSTED_REPORTED_POSITION_SOURCES.contains(&source) => {
            SensorPositionSource::FallbackStatic
        }
        _ => SensorPositionSource::ReportedGps,
    };
    Some(ReportedNodeFix {
        lat_deg,
        lon_deg,
        alt_m,
        position_source,
        reported_accuracy_m: None,
        reported_body_to_world_quaternion_wxyz: reported_body_to_world_quaternion_wxyz(node),
        position_fix_section: position_fix_section_from_node_context(node),
    })
}

/// `node.orientation` as a rotation; `None` when the packet states none.
fn reported_body_to_world_quaternion_wxyz(node: &serde_json::Value) -> Option<[f64; 4]> {
    node
        .get("orientation")
        .filter(|orientation| orientation.is_object())
        .map(|orientation| {
            let angle_deg = |key: &str| {
                orientation
                    .get(key)
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(0.0)
            };
            body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg(
                angle_deg("yaw_deg"),
                angle_deg("pitch_deg"),
                angle_deg("roll_deg"),
            )
        })
}

#[cfg(test)]
#[path = "dsp_geometry_config_tests.rs"]
mod dsp_geometry_config_tests;
