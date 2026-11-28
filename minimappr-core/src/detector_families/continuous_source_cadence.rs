//! Continuous-source cadence (plan package 2D): while a sustained trigger is
//! open, schedule a solve every `cadence_seconds` of the family policy,
//! bypassing the event cooldown. Such a solve may update a track but never
//! start one (`DetectorFamilyPolicy::may_start_track`).
//!
//! Intended contract (pre-declared by 0A; 2D implements): sans-IO state per
//! dispatch gate key; `observe(open, audio_ns) -> Option<cadence solve due>`.
//! Mirrored by `minimappr/core/continuous_source_cadence.py` with a shared
//! fixture.

#[cfg(test)]
#[path = "continuous_source_cadence_tests.rs"]
mod continuous_source_cadence_tests;
