//! Plan 4F flip bar (4K reruns it): under 20 ppm of crystal drift on one
//! node, the cross-node lag error with the fitted-rate timeline must be below
//! the nominal-rate timeline's (step re-anchor + 5 ms drift slew, as shipped).
//! Numbers: `cargo test -p minimappr-sim-gates --test timeline_rate_fit_drift -- --nocapture`.

use minimappr_sim_gates::timeline_drift_trials::{
    LagErrorSummary, RenderedDriftScene, TimelineControlSettings, TimelineDriftScene,
};

fn report(label: &str, summary: &LagErrorSummary) {
    eprintln!(
        "{label}: {} chirps, lag error rms {:.1} us, max {:.1} us, mean {:+.1} us; {} slews, {} fits, final rate offsets {:?} ppb",
        summary.scored_chirps,
        summary.rms_error_s * 1e6,
        summary.max_abs_error_s * 1e6,
        summary.mean_error_s * 1e6,
        summary.drift_slews,
        summary.rate_fits,
        summary.final_rate_offset_ppb,
    );
}

#[test]
fn rate_fit_beats_the_nominal_rate_timeline_under_20_ppm_drift() {
    let no_drift = RenderedDriftScene::render(TimelineDriftScene {
        node_drift_ppm: [0.0, 0.0],
        ..TimelineDriftScene::default()
    });
    let drift = RenderedDriftScene::render(TimelineDriftScene::default());

    let undrifted = no_drift.score(TimelineControlSettings::shipped(false));
    let nominal = drift.score(TimelineControlSettings::shipped(false));
    let fitted = drift.score(TimelineControlSettings::shipped(true));
    report("no drift, nominal-rate timeline", &undrifted);
    report("20 ppm, nominal-rate timeline (slew)", &nominal);
    report("20 ppm, fitted-rate timeline", &fitted);

    assert!(nominal.scored_chirps > 100 && fitted.scored_chirps == nominal.scored_chirps);
    assert!(fitted.rms_error_s < nominal.rms_error_s, "fit rms not below nominal");
    assert!(fitted.max_abs_error_s < nominal.max_abs_error_s, "fit max not below nominal");
    assert_eq!(fitted.drift_slews, 0, "with the fit the slew is only a safety net");
    // A +20 ppm crystal counts fast: its samples are 20 ppm short on packet time.
    assert!((fitted.final_rate_offset_ppb[1] + 19_999).abs() < 500, "{:?}", fitted.final_rate_offset_ppb);
    // The fit costs nothing when there is no drift to fit: compared with the
    // nominal-rate timeline on the same undrifted scene (not the drifted one,
    // which any timeline beats).
    let undrifted_fitted = no_drift.score(TimelineControlSettings::shipped(true));
    report("no drift, fitted-rate timeline", &undrifted_fitted);
    assert!(
        undrifted_fitted.rms_error_s <= undrifted.rms_error_s,
        "fit rms {} above the undrifted nominal {}",
        undrifted_fitted.rms_error_s,
        undrifted.rms_error_s
    );
}
