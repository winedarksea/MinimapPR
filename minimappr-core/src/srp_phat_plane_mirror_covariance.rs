//! Plane-mirror term of the SRP position covariance.
//!
//! The same term the Cartesian re-solve adds (`tdoa_plane_mirror_covariance`):
//! a flat layout cannot tell the solution from its reflection through the
//! sensors' plane, so the published height must hold both. Here the
//! per-channel arrivals are the solve's reference TDOAs (0 for the reference
//! channel), each with the solve's timing std and its node's stated clock
//! offset and position accuracy (over `c`) in quadrature.

use nalgebra::Vector3;

use super::{ReferenceMeasurement, ChannelClockOffsets};
use crate::tdoa_node_position_covariance::SensorNodePositionStd;
use crate::tdoa_plane_mirror_covariance::plane_mirror_covariance_m2;

pub(super) struct SrpMirrorInputs<'a> {
    pub position_m: [f32; 3],
    pub reference_channel: usize,
    pub measurements: &'a [ReferenceMeasurement],
    pub mic_positions_m: &'a [[f32; 3]],
    pub sound_speed_mps: f32,
    pub measurement_time_std_s: f64,
    pub clocks: Option<ChannelClockOffsets<'a>>,
    pub nodes: Option<SensorNodePositionStd<'a>>,
}

fn channel_clock_std_s(clocks: Option<ChannelClockOffsets<'_>>, channel: usize) -> f64 {
    clocks
        .and_then(|clocks| clocks.clock_offset_std_seconds.get(*clocks.clock_index_by_channel.get(channel)?).copied())
        .unwrap_or(0.0)
}

fn channel_position_std_m(nodes: Option<SensorNodePositionStd<'_>>, channel: usize) -> f64 {
    nodes
        .and_then(|nodes| nodes.node_position_std_m.get(*nodes.node_index_by_sensor.get(channel)?).copied())
        .unwrap_or(0.0)
}

/// The mirror term (m^2), or `None` when there is no plane or no measurement.
pub(super) fn srp_plane_mirror_covariance_m2(inputs: &SrpMirrorInputs<'_>) -> Option<[[f32; 3]; 3]> {
    if inputs.measurements.is_empty() {
        return None;
    }
    let sound_speed_mps = f64::from(inputs.sound_speed_mps);
    let channels: Vec<(usize, f64)> = std::iter::once((inputs.reference_channel, 0.0))
        .chain(inputs.measurements.iter().map(|measurement| (measurement.channel_index, f64::from(measurement.tdoa_seconds))))
        .collect();
    let mut sensor_positions_m = Vec::with_capacity(channels.len());
    let mut relative_arrival_s = Vec::with_capacity(channels.len());
    let mut arrival_std_s = Vec::with_capacity(channels.len());
    for (channel, arrival_s) in channels {
        let position = inputs.mic_positions_m.get(channel)?;
        sensor_positions_m.push(Vector3::new(f64::from(position[0]), f64::from(position[1]), f64::from(position[2])));
        relative_arrival_s.push(arrival_s);
        let clock_s = channel_clock_std_s(inputs.clocks, channel);
        let position_s = channel_position_std_m(inputs.nodes, channel) / sound_speed_mps;
        arrival_std_s.push((inputs.measurement_time_std_s.powi(2) + clock_s.powi(2) + position_s.powi(2)).sqrt());
    }
    let position = inputs.position_m;
    plane_mirror_covariance_m2(
        Vector3::new(f64::from(position[0]), f64::from(position[1]), f64::from(position[2])),
        &sensor_positions_m,
        &relative_arrival_s,
        &arrival_std_s,
        sound_speed_mps,
    )
    .map(|covariance| std::array::from_fn(|row| std::array::from_fn(|column| covariance[(row, column)] as f32)))
}
