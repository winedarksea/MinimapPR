//! The app's GNSS lines (same shapes as `GnssRunEventsTest.kt`) parse, keep their nulls and survive a rewrite.

use minimappr_sync_spike::bundle_schema::BundleEvent;

const FIX_LINE: &str = r#"{"t_ns":5,"type":"gnss_fix","latitude_deg":1.5,"longitude_deg":2.5,"altitude_m":null,"horizontal_accuracy_m":3.0,"vertical_accuracy_m":null,"utc_ms":1000,"elapsed_realtime_ns":2000,"elapsed_realtime_now_ns":2500,"provider":"gps","satellites_used":null,"satellites_in_view":null}"#;
const STATE_LINE: &str = r#"{"t_ns":6,"type":"gnss_state","state":"unavailable","reason":"no precise location permission","provider":"gps","fix_count":0,"satellites_used":3,"satellites_in_view":12}"#;

#[test]
fn a_fix_keeps_missing_values_missing() {
    let Some(BundleEvent::GnssFix(fix)) = BundleEvent::from_json_line(FIX_LINE) else { panic!("not a fix") };
    assert_eq!((fix.latitude_deg, fix.longitude_deg, fix.horizontal_accuracy_m), (Some(1.5), Some(2.5), Some(3.0)));
    assert_eq!((fix.altitude_m, fix.vertical_accuracy_m, fix.satellites_used), (None, None, None));
    assert_eq!((fix.utc_ms, fix.elapsed_realtime_ns, fix.provider.as_deref()), (Some(1000), Some(2000), Some("gps")));
}

#[test]
fn both_lines_survive_a_rewrite() {
    for line in [FIX_LINE, STATE_LINE] {
        let event = BundleEvent::from_json_line(line).expect("parses");
        assert_eq!(BundleEvent::from_json_line(&event.to_json_line()), Some(event));
    }
}
