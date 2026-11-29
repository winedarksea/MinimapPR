//! Worker-level detection funnel (plan 5B): a quiet-site session's frames
//! land in the per-reason trigger and solve counters `/api/v1/dsp/status`
//! reports.

use super::dsp_worker_localization_trigger_tests::{quiet_site_config, quiet_site_session_counted};
use super::*;

fn count(map: &std::collections::BTreeMap<String, u64>, key: &str) -> u64 {
    map.get(key).copied().unwrap_or(0)
}

#[tokio::test]
async fn quiet_site_session_fills_the_trigger_and_solve_funnel() {
    let diagnostics = Arc::new(IngestDiagnostics::default());
    quiet_site_session_counted(quiet_site_config(true), 0, Some(diagnostics.clone())).await;
    let funnel = diagnostics.detection_funnel().snapshot();

    // The faint call opens exactly one relative-trigger solve; its later
    // frames fall inside that event's same-event window.
    assert_eq!(
        funnel.triggers_opened_by_kind,
        std::collections::BTreeMap::from([("event_trigger_noise_floor_relative".to_string(), 1)])
    );
    let rejections = &funnel.trigger_rejections_by_reason;
    assert!(
        count(rejections, "relative_trigger_warm_up") > 0,
        "{rejections:?}"
    );
    assert!(count(rejections, "below_gate") > 0, "{rejections:?}");
    assert!(count(rejections, "same_event") > 0, "{rejections:?}");
    assert_eq!(count(rejections, "single_point_node"), 0);

    // Every attempted solve is either usable or dropped for a named reason.
    assert!(funnel.localization_solves_usable >= 1, "{funnel:?}");
    let solve_drops: u64 = funnel
        .localization_drops_by_reason
        .iter()
        .filter(|(reason, _)| reason.as_str() != "no_window")
        .map(|(_, dropped)| dropped)
        .sum();
    assert_eq!(
        funnel.localization_solves_attempted,
        funnel.localization_solves_usable + solve_drops
    );
}

#[tokio::test]
async fn absolute_only_site_reports_below_gate_not_warm_up() {
    let diagnostics = Arc::new(IngestDiagnostics::default());
    quiet_site_session_counted(quiet_site_config(false), 0, Some(diagnostics.clone())).await;
    let funnel = diagnostics.detection_funnel().snapshot();
    // The faint call sits under the absolute gate: nothing opens, and with
    // the relative trigger off no frame is a warm-up rejection.
    assert!(funnel.triggers_opened_by_kind.is_empty(), "{funnel:?}");
    let rejections = &funnel.trigger_rejections_by_reason;
    assert_eq!(count(rejections, "relative_trigger_warm_up"), 0);
    assert!(count(rejections, "below_gate") > 0, "{rejections:?}");
}
