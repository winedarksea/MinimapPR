//! The simulator keeps its own copy of the sound-speed model (it is an
//! independent oracle and does not link `minimappr-core`), so pin it to the
//! fixture the server's Rust and Python models are tested against: a drift
//! here would bias every simulated TDOA relative to the localizer.

use minimappr_sim::physics::constants::speed_of_sound_mps;
use serde_json::Value;

const SOUND_SPEED_CASES_JSON: &str = include_str!("../../tests/fixtures/sound_speed_cases.json");

#[test]
fn simulator_sound_speed_matches_shared_fixture() {
    let fixture: Value = serde_json::from_str(SOUND_SPEED_CASES_JSON).unwrap();
    let tolerance = fixture["tolerance_mps"].as_f64().unwrap();
    for case in fixture["model_cases"].as_array().unwrap() {
        let actual = speed_of_sound_mps(
            case["temperature_c"].as_f64().unwrap(),
            case["humidity_fraction"].as_f64().unwrap(),
        );
        let expected = case["expected_sound_speed_mps"].as_f64().unwrap();
        assert!((actual - expected).abs() <= tolerance, "{}: {actual} != {expected}", case["name"]);
    }
}
