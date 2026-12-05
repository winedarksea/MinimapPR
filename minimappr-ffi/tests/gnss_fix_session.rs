//! A location fix reported through `report_gnss_fix` rides the joiner's next
//! heartbeat and lands in the host's member table (`gps_fixes` source),
//! stamped with the device sample the capture anchor maps its time to.

mod support;

use minimappr_ffi::error::FieldFfiError;
use support::two_phone_session::{world, JOINER_NODE_ID, SECOND_NS, SESSION_ID, STEP_NS};

const LATITUDE_DEG: f64 = 44.987;
const LONGITUDE_DEG: f64 = -93.258;
const ACCURACY_M: f32 = 4.5;
const CAPTURE_SAMPLE_RATE_HZ: f64 = 48_000.0;
/// Heartbeat interval (5 s) plus delivery slack.
const HEARTBEAT_WAIT_NS: i64 = 7 * SECOND_NS;

#[test]
fn joiner_fix_reaches_the_host_in_its_next_heartbeat() {
    let mut world = world(SESSION_ID);
    world.run_until(10 * SECOND_NS, STEP_NS);
    assert!(world.phones[0].device.sync_status().member_gnss_fixes.is_empty(), "no fix reported yet");

    let fix_true_ns = world.true_now_ns - SECOND_NS;
    let joiner = &world.phones[1];
    let local_now_ns = joiner.local_ns(world.true_now_ns);
    let actions = joiner
        .device
        .report_gnss_fix(local_now_ns, LATITUDE_DEG, LONGITUDE_DEG, Some(260.0), ACCURACY_M, joiner.local_ns(fix_true_ns))
        .expect("fix accepted");
    let expected_sample = joiner.audio_seconds_at(fix_true_ns as f64 / 1e9) * CAPTURE_SAMPLE_RATE_HZ;
    world.handle_actions(1, actions);
    world.run_until(world.true_now_ns + HEARTBEAT_WAIT_NS, STEP_NS);

    let host = world.phones[0].device.sync_status();
    let [fix] = host.member_gnss_fixes.as_slice() else { panic!("expected the joiner's fix only: {:?}", host.member_gnss_fixes) };
    assert_eq!(fix.node_id, JOINER_NODE_ID);
    assert_eq!((fix.latitude_deg, fix.longitude_deg, fix.horizontal_accuracy_m), (LATITUDE_DEG, LONGITUDE_DEG, ACCURACY_M));
    // Capture anchors are 1 Hz with jitter-free synthetic timestamps: within a few samples.
    assert!((fix.fix_device_sample_index as f64 - expected_sample).abs() < 5.0, "sample {} vs {expected_sample}", fix.fix_device_sample_index);
    assert!(world.phones[1].device.sync_status().member_gnss_fixes.is_empty(), "joiners keep no member table");
}

#[test]
fn out_of_range_fixes_are_refused() {
    let mut world = world(SESSION_ID);
    world.run_until(5 * SECOND_NS, STEP_NS);
    let joiner = &world.phones[1];
    let now = joiner.local_ns(world.true_now_ns);
    for (latitude, longitude, accuracy) in [(91.0, 0.0, 5.0), (0.0, 181.0, 5.0), (f64::NAN, 0.0, 5.0), (0.0, 0.0, 0.0), (0.0, 0.0, f32::INFINITY)] {
        let result = joiner.device.report_gnss_fix(now, latitude, longitude, None, accuracy, now);
        assert!(matches!(result, Err(FieldFfiError::InvalidArgument { .. })), "{latitude} {longitude} {accuracy}: {result:?}");
    }
}
