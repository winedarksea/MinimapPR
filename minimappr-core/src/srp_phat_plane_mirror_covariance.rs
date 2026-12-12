//! Plane-mirror term of the SRP position covariance.
//!
//! The same term the Cartesian re-solve adds (`tdoa_plane_mirror_covariance`):
//! a flat layout cannot tell the solution from its reflection through the
//! sensors' plane, so the published height must hold both. Here the
//! per-channel arrivals are the solve's reference TDOAs (0 for the reference
//! channel) with the solve's timing std; each clock's stated offset and each
//! node's position accuracy (over `c`) are offsets its channels share.

use nalgebra::Vector3;

use super::{ReferenceMeasurement, ChannelClockOffsets};
use crate::tdoa_node_position_covariance::SensorNodePositionStd;
use crate::tdoa_plane_mirror_covariance::{common_arrival_offsets, plane_mirror_covariance_m2};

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
    for (channel, arrival_s) in &channels {
        let position = inputs.mic_positions_m.get(*channel)?;
        sensor_positions_m.push(Vector3::new(f64::from(position[0]), f64::from(position[1]), f64::from(position[2])));
        relative_arrival_s.push(*arrival_s);
    }
    let mut common_offsets = Vec::new();
    if let Some(clocks) = inputs.clocks {
        common_offsets.extend(common_arrival_offsets(
            channels.len(),
            |sensor| {
                let clock = *clocks.clock_index_by_channel.get(channels[sensor].0)?;
                Some((clock, *clocks.clock_offset_std_seconds.get(clock)?))
            },
            1.0,
        ));
    }
    if let Some(nodes) = inputs.nodes {
        common_offsets.extend(common_arrival_offsets(
            channels.len(),
            |sensor| {
                let node = *nodes.node_index_by_sensor.get(channels[sensor].0)?;
                Some((node, *nodes.node_position_std_m.get(node)?))
            },
            1.0 / sound_speed_mps,
        ));
    }
    let position = inputs.position_m;
    plane_mirror_covariance_m2(
        Vector3::new(f64::from(position[0]), f64::from(position[1]), f64::from(position[2])),
        &sensor_positions_m,
        &relative_arrival_s,
        inputs.measurement_time_std_s,
        &common_offsets,
        sound_speed_mps,
    )
    .map(|covariance| std::array::from_fn(|row| std::array::from_fn(|column| covariance[(row, column)] as f32)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tdoa_plane_mirror_covariance::CommonArrivalOffset;

    const SOUND_SPEED_MPS: f32 = 343.0;
    const LEVEL_MICS_M: [[f32; 3]; 5] = [[0.0, 0.0, 1.5], [40.0, 0.0, 1.5], [0.0, 40.0, 1.5], [40.0, 40.0, 1.5], [20.0, -10.0, 1.5]];

    fn level_measurements(source: [f32; 3], reference_channel: usize) -> Vec<ReferenceMeasurement> {
        let arrival = |channel: usize| {
            let mic = LEVEL_MICS_M[channel];
            ((source[0] - mic[0]).powi(2) + (source[1] - mic[1]).powi(2) + (source[2] - mic[2]).powi(2)).sqrt() / SOUND_SPEED_MPS
        };
        (0..LEVEL_MICS_M.len())
            .filter(|channel| *channel != reference_channel)
            .map(|channel| ReferenceMeasurement {
                channel_index: channel,
                tdoa_seconds: arrival(channel) - arrival(reference_channel),
                peak_value: 1.0,
                weight: 1.0,
            })
            .collect()
    }

    fn inputs<'a>(
        source: [f32; 3],
        measurements: &'a [ReferenceMeasurement],
        clocks: Option<ChannelClockOffsets<'a>>,
        nodes: Option<SensorNodePositionStd<'a>>,
    ) -> SrpMirrorInputs<'a> {
        SrpMirrorInputs {
            position_m: source,
            reference_channel: 2,
            measurements,
            mic_positions_m: &LEVEL_MICS_M,
            sound_speed_mps: SOUND_SPEED_MPS,
            measurement_time_std_s: 1.0e-5,
            clocks,
            nodes,
        }
    }

    #[test]
    fn level_layout_holds_the_mirror_below_the_mics() {
        let source = [15.0, 25.0, 11.5];
        let measurements = level_measurements(source, 2);
        let term = srp_plane_mirror_covariance_m2(&inputs(source, &measurements, None, None)).expect("term");
        // Mirror 20 m below the mic plane, w = 0.5: 0.5 * 20^2 vertical, nothing horizontal.
        assert!((term[2][2] - 200.0).abs() < 0.5, "{term:?}");
        assert!(term[0][0].abs() < 1.0e-3 && term[1][1].abs() < 1.0e-3, "{term:?}");
    }

    #[test]
    fn channels_on_one_clock_or_node_share_one_offset() {
        let source = [15.0, 25.0, 11.5];
        let measurements = level_measurements(source, 2);
        // Channels 0 and 1 on clock 0 / node 0; the rest each on their own.
        let clock_index_by_channel = [0_usize, 0, 1, 2, 3];
        let clock_offset_std_seconds = [2.0e-3, 1.0e-6, 2.0e-3, 5.0e-2];
        let node_index_by_sensor = [0_usize, 0, 1, 2, 3];
        let node_position_std_m = [3.0, 0.5, 3.0, 3.0];
        let actual = srp_plane_mirror_covariance_m2(&inputs(
            source,
            &measurements,
            Some(ChannelClockOffsets { clock_index_by_channel: &clock_index_by_channel, clock_offset_std_seconds: &clock_offset_std_seconds }),
            Some(SensorNodePositionStd { node_index_by_sensor: &node_index_by_sensor, node_position_std_m: &node_position_std_m }),
        ))
        .expect("term");
        // Arrivals in channel order reference first: [2, 0, 1, 3, 4].
        let sensors: Vec<Vector3<f64>> = [2_usize, 0, 1, 3, 4]
            .iter()
            .map(|channel| LEVEL_MICS_M[*channel].map(f64::from))
            .map(|mic| Vector3::new(mic[0], mic[1], mic[2]))
            .collect();
        let relative_arrival_s: Vec<f64> =
            std::iter::once(0.0).chain(measurements.iter().map(|measurement| f64::from(measurement.tdoa_seconds))).collect();
        let c = f64::from(SOUND_SPEED_MPS);
        let offsets = vec![
            CommonArrivalOffset { sensor_indices: vec![1, 2], std_s: 2.0e-3 },
            CommonArrivalOffset { sensor_indices: vec![0], std_s: 1.0e-6 },
            CommonArrivalOffset { sensor_indices: vec![3], std_s: 2.0e-3 },
            CommonArrivalOffset { sensor_indices: vec![4], std_s: 5.0e-2 },
            CommonArrivalOffset { sensor_indices: vec![1, 2], std_s: 3.0 / c },
            CommonArrivalOffset { sensor_indices: vec![0], std_s: 0.5 / c },
            CommonArrivalOffset { sensor_indices: vec![3], std_s: 3.0 / c },
            CommonArrivalOffset { sensor_indices: vec![4], std_s: 3.0 / c },
        ];
        let expected = plane_mirror_covariance_m2(
            Vector3::new(f64::from(source[0]), f64::from(source[1]), f64::from(source[2])),
            &sensors,
            &relative_arrival_s,
            1.0e-5,
            &offsets,
            c,
        )
        .expect("core term");
        for row in 0..3 {
            for column in 0..3 {
                let difference = (f64::from(actual[row][column]) - expected[(row, column)]).abs();
                assert!(difference <= 1.0e-4 * expected.abs().max().max(1.0), "[{row}][{column}] {actual:?} vs {expected}");
            }
        }
    }

    #[test]
    fn no_measurement_or_an_unknown_channel_gives_no_term() {
        let source = [15.0, 25.0, 11.5];
        assert!(srp_plane_mirror_covariance_m2(&inputs(source, &[], None, None)).is_none());
        let unknown = [ReferenceMeasurement { channel_index: 9, tdoa_seconds: 0.0, peak_value: 1.0, weight: 1.0 }];
        assert!(srp_plane_mirror_covariance_m2(&inputs(source, &unknown, None, None)).is_none());
    }
}
