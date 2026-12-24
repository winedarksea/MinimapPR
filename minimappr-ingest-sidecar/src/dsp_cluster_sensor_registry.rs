//! Solve-sensor registry: which sensors back each solve buffer, in which
//! order, at which positions and sample rates.
//!
//! Routing: a node is first validated against its OWN array offsets
//! (`dsp_node_array_geometry_gate`), then placed into its explicit cluster or
//! the automatic site cluster. A node that cannot be placed solves node-local
//! with its own offsets and a stated reason.
//!
//! Buffer channel order is sensor order (node id, then channel), so every
//! arrival order produces the same layout. A join or eviction that would move
//! an existing channel is reported to the worker through
//! [`plan_buffer_channel_reconcile`], which then moves the audio with it.
//!
//! Bounded: sensors not refreshed within
//! `localization_sensor_registry_stale_seconds` are evicted, and empty
//! buffer sets are dropped.

use super::*;
use crate::dsp_geometry_config::{reported_node_fix_from_node_context, SiteGeometryState};
use crate::srp_phat::HalfSpace;
use minimappr_core::localization_sensor_entry::{
    CoordinateFrameKind, SensorPositionSource, SolveBufferScope, SolveCoordinateFrame,
};

const DEFAULT_STREAM_ID: &str = "audio_main";
const NANOSECONDS_PER_SECOND_F64: f64 = 1_000_000_000.0;

/// One node's ingest, as the registry needs it.
pub(crate) struct NodeRoutingRequest<'a> {
    pub(crate) stream_key: &'a str,
    pub(crate) manifest: &'a DspManifest,
    pub(crate) channel_count: usize,
    pub(crate) sample_rate_hz: u32,
    pub(crate) now_ns: u128,
}

#[derive(Clone, Debug)]
pub(crate) struct SensorRoute {
    pub(crate) buffer_key: String,
    /// Sensor id behind every buffer channel, in buffer order.
    pub(crate) buffer_sensor_ids: Arc<Vec<String>>,
    /// Buffer channel of each of the node's decoded channels.
    pub(crate) buffer_channel_indices: Vec<usize>,
    pub(crate) layout: Arc<SolveSensorLayout>,
}

pub(crate) struct NodeRoutingOutcome {
    pub(crate) route: SensorRoute,
    /// Set when the node's own array cannot run the spatial pipeline at all.
    pub(crate) large_array_omni_fallback_reason: Option<&'static str>,
}

pub(crate) struct ClusterSensorRegistry {
    sets_by_buffer_key: HashMap<String, BufferSensorSet>,
    max_solve_sensors: usize,
    stale_after_ns: u128,
    /// Revisions are issued from one counter so a buffer set that is evicted
    /// and rebuilt never reports a revision it already used.
    last_issued_layout_revision: u64,
    /// `localization_planar_half_space`: an undeclared planar node's side.
    planar_half_space_default: HalfSpace,
}

fn issue_layout_revision(last_issued_layout_revision: &mut u64) -> u64 {
    *last_issued_layout_revision += 1;
    *last_issued_layout_revision
}

impl ClusterSensorRegistry {
    pub(crate) fn new(config: &crate::localization_solve_config::LocalizationSolveConfig) -> Self {
        Self {
            sets_by_buffer_key: HashMap::new(),
            max_solve_sensors: config.localization_max_solve_sensors,
            stale_after_ns: (config.localization_sensor_registry_stale_seconds.max(0.0)
                * NANOSECONDS_PER_SECOND_F64)
                .round() as u128,
            last_issued_layout_revision: 0,
            planar_half_space_default: config.localization_planar_half_space,
        }
    }

    /// `site_geometry` is the frame + placements in effect now (pushed, or the
    /// automatic GPS frame, which may adopt its origin on this call).
    pub(crate) fn route_node(
        &mut self,
        request: &NodeRoutingRequest,
        site_geometry: &mut SiteGeometryState,
    ) -> NodeRoutingOutcome {
        let node_id = stream_key_node_id(request.stream_key);
        let node = request
            .manifest
            .node_context
            .as_ref()
            .and_then(|context| context.get("node"));
        // Operator offsets (pushed `sensor_offsets_m`) stand in for the packet's
        // at the array gate, so gate, routing and placement see one array.
        let overrides = NodeArrayOverrides {
            sensor_offsets_m: site_geometry.operator_sensor_offsets_m(node_id, request.channel_count),
            mount_height: site_geometry.operator_mount_height(node_id),
        };
        let array = match validate_node_array_geometry_with_overrides(
            node,
            request.channel_count,
            overrides,
            self.planar_half_space_default,
        ) {
            NodeArrayGeometryVerdict::LargeArrayOmniFallback { reason } => {
                self.leave_automatic_cluster(request.stream_key, node_id);
                return NodeRoutingOutcome {
                    route: self.unbuffered_large_array_route(request, node_id),
                    large_array_omni_fallback_reason: Some(reason),
                };
            }
            NodeArrayGeometryVerdict::Usable(array) => Some(array),
            NodeArrayGeometryVerdict::UnusableSmallArray => None,
        };
        let explicit_cluster = explicit_cluster_declaration(request.manifest);
        // A node routed anywhere else must not linger in the automatic
        // cluster for the stale window: its silent channels there would hold
        // every coverage wait.
        if !matches!(explicit_cluster, ExplicitClusterDeclaration::Absent) || array.is_none() {
            self.leave_automatic_cluster(request.stream_key, node_id);
        }
        let routed = match explicit_cluster {
            ExplicitClusterDeclaration::Declared(cluster) => {
                self.route_into_explicit_cluster(request, node_id, array.as_ref(), cluster)
            }
            ExplicitClusterDeclaration::Incomplete => {
                Err(NodeLocalRoutingReason::ExplicitClusterIncomplete)
            }
            ExplicitClusterDeclaration::Absent => match &array {
                Some(array) => {
                    self.route_into_automatic_cluster(request, node_id, node, array, site_geometry)
                }
                None => Err(NodeLocalRoutingReason::NodeArrayGeometryUnusable),
            },
        };
        let route = routed.unwrap_or_else(|reason| {
            debug!(
                stream_key = request.stream_key,
                reason = reason.as_str(),
                "node solves node-local"
            );
            // Up in body axes: the rotation's world-z row.
            let [_, _, up_in_body_frame] = site_geometry
                .node_body_to_world_rotation(node_id, node, request.channel_count);
            let up_direction = up_in_body_frame.map(|axis| axis as f32);
            self.route_node_local(request, node_id, array.as_ref(), up_direction, reason)
        });
        NodeRoutingOutcome {
            route,
            large_array_omni_fallback_reason: None,
        }
    }

    /// Stale-stream purge: the buffer is gone, so is its sensor set.
    pub(crate) fn forget_buffer(&mut self, buffer_key: &str) {
        self.sets_by_buffer_key.remove(buffer_key);
    }

    /// Periodic sweep so sets whose buffers are never routed again still shrink.
    pub(crate) fn evict_stale_sensors(&mut self, now_ns: u128) {
        let stale_after_ns = self.stale_after_ns;
        let last_issued = &mut self.last_issued_layout_revision;
        self.sets_by_buffer_key.retain(|_, set| {
            if set.evict_stale(now_ns, stale_after_ns) {
                set.layout_revision = issue_layout_revision(last_issued);
            }
            !set.sensors.is_empty()
        });
    }

    #[cfg(test)]
    pub(crate) fn tracked_sensor_count(&self) -> usize {
        self.sets_by_buffer_key
            .values()
            .map(|set| set.sensors.len())
            .sum()
    }

    fn route_into_explicit_cluster(
        &mut self,
        request: &NodeRoutingRequest,
        node_id: &str,
        array: Option<&ValidatedNodeArray>,
        cluster: ExplicitClusterSensorList,
    ) -> Result<SensorRoute, NodeLocalRoutingReason> {
        if cluster.sensors.len() < EXPLICIT_CLUSTER_MIN_SENSOR_COUNT {
            return Err(NodeLocalRoutingReason::ExplicitClusterBelowMinimumSensors);
        }
        let every_channel_declared = (0..request.channel_count)
            .all(|channel| cluster.declares(&sensor_id_for_node_channel(node_id, channel)));
        if !every_channel_declared {
            return Err(NodeLocalRoutingReason::NodeChannelsMissingFromExplicitCluster);
        }
        let buffer_key = cluster_buffer_key(&cluster.cluster_id, request.stream_key);
        let set = self
            .sets_by_buffer_key
            .entry(buffer_key.clone())
            .or_insert_with(|| {
                BufferSensorSet::new(
                    SolveBufferScope::ExplicitCluster,
                    Some(cluster.cluster_id.clone()),
                )
            });
        let mut changed = set.evict_stale(request.now_ns, self.stale_after_ns);
        let reporting_sensor_ids: Vec<String> = (0..request.channel_count)
            .map(|channel| sensor_id_for_node_channel(node_id, channel))
            .collect();
        for (sensor_id, position_m) in &cluster.sensors {
            let is_reporting_sensor = reporting_sensor_ids.contains(sensor_id);
            changed |= set.observe(
                sensor_id,
                SensorObservation {
                    position_m: *position_m,
                    position_source: SensorPositionSource::ExplicitClusterManifest,
                    position_std_m: None,
                    sample_rate_hz: is_reporting_sensor.then_some(request.sample_rate_hz),
                },
                request.now_ns,
            );
        }
        set.set_node_half_space(
            node_id,
            array.map_or(HalfSpace::None, |array| array.half_space),
        );
        if changed {
            set.layout_revision = issue_layout_revision(&mut self.last_issued_layout_revision);
        }
        let frame = SolveCoordinateFrame {
            frame_id: None,
            kind: CoordinateFrameKind::ExplicitClusterPositions,
            origin: None,
            projection: None,
        };
        Ok(snapshot_route(
            set,
            buffer_key,
            request,
            node_id,
            RouteSnapshotContext {
                coordinate_frame: frame,
                geometry_push_revision: None,
                node_local_routing_reason: None,
                geometry_unusable_node_id: None,
                max_solve_sensors: self.max_solve_sensors,
            },
        ))
    }

    fn route_into_automatic_cluster(
        &mut self,
        request: &NodeRoutingRequest,
        node_id: &str,
        node: Option<&serde_json::Value>,
        array: &ValidatedNodeArray,
        site_geometry: &mut SiteGeometryState,
    ) -> Result<SensorRoute, NodeLocalRoutingReason> {
        let buffer_key = cluster_buffer_key(AUTOMATIC_GPS_CLUSTER_ID, request.stream_key);
        let member = AutomaticClusterMember {
            body_offsets_m: array.body_offsets_m.clone(),
            reported_fix: node.and_then(reported_node_fix_from_node_context),
        };
        let placed = match place_automatic_cluster_member(site_geometry, node_id, &member) {
            Ok(placed) => Some(placed),
            // A packet without a fix, or a momentarily untrusted one (gps <->
            // gps_fallback flapping), keeps the member's last trusted placement
            // for the stale window: leaving and rejoining would reorder the
            // shared buffer, emptying its audio and releasing parked solves.
            // The held sensors are not refreshed, so they expire on schedule.
            Err(_) if self.holds_trusted_placement(&buffer_key, node_id, request) => None,
            Err(_) => {
                // Past the hold, a member that lost its trusted position must
                // not keep lending its last one to the shared buffer.
                self.leave_automatic_cluster(request.stream_key, node_id);
                return Err(NodeLocalRoutingReason::NodePositionUntrustedNoOverride);
            }
        };
        let set = self
            .sets_by_buffer_key
            .entry(buffer_key.clone())
            .or_insert_with(|| {
                BufferSensorSet::new(
                    SolveBufferScope::AutomaticSiteCluster,
                    Some(AUTOMATIC_GPS_CLUSTER_ID.to_string()),
                )
            });
        let mut changed = set.evict_stale(request.now_ns, self.stale_after_ns);
        if let Some(placed) = placed {
            changed |= set.retain_node_channels(node_id, request.channel_count);
            for (channel_index, position_m) in placed.sensor_positions_m.into_iter().enumerate() {
                changed |= set.observe(
                    &sensor_id_for_node_channel(node_id, channel_index),
                    SensorObservation {
                        position_m,
                        position_source: placed.position_source,
                        position_std_m: placed.position_std_m,
                        sample_rate_hz: Some(request.sample_rate_hz),
                    },
                    request.now_ns,
                );
            }
            set.automatic_members.insert(node_id.to_string(), member);
        }
        changed |= replace_other_automatic_cluster_members(set, site_geometry, node_id);
        set.set_node_half_space(node_id, array.half_space);
        let coordinate_frame = site_geometry.coordinate_frame();
        changed |= set.adopt_coordinate_frame(&coordinate_frame);
        if changed {
            set.layout_revision = issue_layout_revision(&mut self.last_issued_layout_revision);
        }
        let context = RouteSnapshotContext {
            coordinate_frame,
            geometry_push_revision: site_geometry.geometry_push_revision(),
            node_local_routing_reason: None,
            geometry_unusable_node_id: None,
            max_solve_sensors: self.max_solve_sensors,
        };
        Ok(snapshot_route(set, buffer_key, request, node_id, context))
    }

    /// True while every one of the node's channels still sits in the
    /// automatic cluster from a trusted placement younger than the stale window.
    fn holds_trusted_placement(
        &self,
        buffer_key: &str,
        node_id: &str,
        request: &NodeRoutingRequest,
    ) -> bool {
        self.sets_by_buffer_key.get(buffer_key).is_some_and(|set| {
            set.automatic_members.contains_key(node_id)
                && set.node_sensors_fresh(
                    node_id,
                    request.channel_count,
                    request.now_ns,
                    self.stale_after_ns,
                )
        })
    }

    fn leave_automatic_cluster(&mut self, stream_key: &str, node_id: &str) {
        let buffer_key = cluster_buffer_key(AUTOMATIC_GPS_CLUSTER_ID, stream_key);
        if let Some(set) = self.sets_by_buffer_key.get_mut(&buffer_key) {
            if set.remove_node(node_id) {
                set.layout_revision = issue_layout_revision(&mut self.last_issued_layout_revision);
            }
        }
    }

    fn route_node_local(
        &mut self,
        request: &NodeRoutingRequest,
        node_id: &str,
        array: Option<&ValidatedNodeArray>,
        up_direction: [f32; 3],
        reason: NodeLocalRoutingReason,
    ) -> SensorRoute {
        let buffer_key = request.stream_key.to_string();
        let set = self
            .sets_by_buffer_key
            .entry(buffer_key.clone())
            .or_insert_with(|| BufferSensorSet::new(SolveBufferScope::NodeLocal, None));
        let changed = observe_node_body_sensors(set, request, node_id, array);
        set.up_direction = up_direction;
        if changed {
            set.layout_revision = issue_layout_revision(&mut self.last_issued_layout_revision);
        }
        let context = node_body_snapshot_context(Some(reason), None, self.max_solve_sensors);
        snapshot_route(set, buffer_key, request, node_id, context)
    }

    /// Large-array omni renders bypass the buffers, so nothing is retained.
    fn unbuffered_large_array_route(
        &self,
        request: &NodeRoutingRequest,
        node_id: &str,
    ) -> SensorRoute {
        let mut set = BufferSensorSet::new(SolveBufferScope::NodeLocal, None);
        observe_node_body_sensors(&mut set, request, node_id, None);
        set.layout_revision = self.last_issued_layout_revision;
        let context = node_body_snapshot_context(
            Some(NodeLocalRoutingReason::NodeArrayGeometryUnusable),
            Some(node_id.to_string()),
            self.max_solve_sensors,
        );
        snapshot_route(
            &set,
            request.stream_key.to_string(),
            request,
            node_id,
            context,
        )
    }
}

/// The node's own channels at their body offsets (zeros when it has none:
/// such a node never solves, but every channel still needs a layout entry).
fn observe_node_body_sensors(
    set: &mut BufferSensorSet,
    request: &NodeRoutingRequest,
    node_id: &str,
    array: Option<&ValidatedNodeArray>,
) -> bool {
    let mut changed = set.retain_node_channels(node_id, request.channel_count);
    for channel_index in 0..request.channel_count {
        let offset = array
            .and_then(|array| array.body_offsets_m.get(channel_index))
            .copied()
            .unwrap_or([0.0; 3]);
        changed |= set.observe(
            &sensor_id_for_node_channel(node_id, channel_index),
            SensorObservation {
                position_m: offset.map(f64::from),
                position_source: SensorPositionSource::NodeBodyOffset,
                position_std_m: None,
                sample_rate_hz: Some(request.sample_rate_hz),
            },
            request.now_ns,
        );
    }
    set.set_node_half_space(
        node_id,
        array.map_or(HalfSpace::None, |array| array.half_space),
    );
    changed
}

/// Shared multi-node buffers are keyed `cluster::<cluster_id>::<stream_id>`.
fn cluster_buffer_key(cluster_id: &str, stream_key: &str) -> String {
    let stream_id = stream_key_stream_id(stream_key).unwrap_or(DEFAULT_STREAM_ID);
    format!("{CLUSTER_BUFFER_KEY_PREFIX}{cluster_id}::{stream_id}")
}

#[cfg(test)]
#[path = "dsp_cluster_sensor_registry_tests.rs"]
mod dsp_cluster_sensor_registry_tests;

#[cfg(test)]
#[path = "dsp_cluster_sensor_registry_geometry_tests.rs"]
mod dsp_cluster_sensor_registry_geometry_tests;

#[cfg(test)]
#[path = "dsp_cluster_sensor_registry_mount_height_tests.rs"]
mod dsp_cluster_sensor_registry_mount_height_tests;
