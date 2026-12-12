//! Faint-call agreement: the second route to localization.
//!
//! A call whose reports all sit below the localize-to-track score is still
//! localized when enough distinct phones report the same top label, each at
//! or above a lower floor, with onsets that agree to the island's delay. A
//! single phone's overlapping windows count once. The route only makes the
//! call eligible for a fix; the call's species belief (what the picture
//! shows as its confidence) is still the members' own max-merged scores.

/// Agreement route tunables. Its clip budget is separate from, and on top
/// of, the island's main clip budget, so faint choruses cannot starve the
/// strong calls the main budget is sized for.
#[derive(Debug, Clone, PartialEq)]
pub struct FaintCallAgreementConfig {
    pub enabled: bool,
    /// Three phones give a 2D fix (`ClipFetchConfig::minimum_clips_for_fix`),
    /// and three independent classifiers agreeing on one label at one onset
    /// is far less likely to be noise than any single weak report.
    pub minimum_distinct_reporting_nodes: usize,
    /// Each agreeing report's top score must reach this. 0.35 sits above the
    /// 0.25 report threshold (a bare-threshold report is mostly noise) and
    /// admits the 0.40–0.45 reports the review saw never localize.
    pub faint_report_floor_score: f32,
    /// Agreeing anchors span at most the island's largest delay plus this.
    /// Tighter than `MatcherConfig::onset_match_margin_s` (0.15 s, which also
    /// absorbs an echo picked as the anchor): three 20 ms Stage-1 hops of
    /// onset timing jitter on a faint call, nothing more.
    pub onset_compatibility_margin_s: f64,
    /// Per-island token bucket for clips fetched by this route: two
    /// six-clip calls at once, then one every 6 s, against the main budget's
    /// 36 clips and 4 clips/s. A call is charged at most the burst, so a
    /// readiness cap above it still lets the route run; a burst under one
    /// clip turns the route off.
    pub clip_budget_burst: f64,
    pub clip_budget_refill_per_s: f64,
}

impl Default for FaintCallAgreementConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            minimum_distinct_reporting_nodes: 3,
            faint_report_floor_score: 0.35,
            onset_compatibility_margin_s: 0.06,
            clip_budget_burst: 12.0,
            clip_budget_refill_per_s: 1.0,
        }
    }
}
