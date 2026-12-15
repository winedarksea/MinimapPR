//! Continuous-source cadence: while a sustained trigger is
//! open, schedule a solve every `cadence_seconds` of the family policy,
//! bypassing the event cooldown. Such a solve may update a track but never
//! start one (`DetectorFamilyPolicy::may_start_track`, attempt kind
//! `continuous_source_cadence`).
//!
//! Why: a drone flying past keeps its trigger level up for tens of seconds,
//! but the event trigger fires at most once per cooldown (0.8 s), so a track
//! gets too few fixes to follow a 25 m/s target. The cadence keeps the solve
//! rate tied to time while the source keeps sounding.
//!
//! Sans-IO state machine, one per dispatch gate, fed every frame:
//! - `Closed` -> `Open` on a frame with open evidence. The opening frame is
//!   the event trigger's job; the first cadence solve is one cadence later.
//! - `Open`: a frame with evidence at or past the next due time is a cadence
//!   solve; due times advance on a fixed grid (missed slots are skipped, never
//!   burst), so the mean rate equals the cadence. A solve of another family
//!   on the gate re-phases the grid (a fix just happened).
//! - Quiet frames never solve; `close_after_quiet_seconds` without evidence
//!   closes the gate (bridges a faint source's flicker around the gate).
//! - `max_open_seconds` after opening the gate is `Exhausted`: no more
//!   cadence solves until it closes. Bounds the cost of a source that never
//!   stops (a generator, steady wind) and that cadence fixes cannot turn into
//!   a track anyway.
//! - Audio time is clamped monotonic (frames of a cluster's nodes interleave
//!   by milliseconds); a step back beyond the quiet window (a buffer
//!   re-anchor) resets to `Closed`.
//!
//! Mirrors the reference Python implementation in the MinimapPR repository; both are checked
//! against the same test vectors.

use serde::{Deserialize, Serialize};

use super::{builtin_detector_family_policy, DetectorFamily, DetectorFamilyPolicy};

/// Bridges a faint drone's frame-to-frame flicker around the trigger level
/// (several frames) while closing within one cadence of the source ending.
pub const DEFAULT_CONTINUOUS_SOURCE_CLOSE_AFTER_QUIET_SECONDS: f64 = 0.4;
/// A flyby at 5 m/s across a 300 m audible span lasts ~60 s; three minutes
/// covers a slow pass or a short hover, and caps a never-ending source.
pub const DEFAULT_CONTINUOUS_SOURCE_MAX_OPEN_SECONDS: f64 = 180.0;

const NANOSECONDS_PER_SECOND_F64: f64 = 1.0e9;

/// Seconds to whole nanoseconds, half away from zero (Python mirrors it).
fn seconds_to_ns(seconds: f64) -> u128 {
    (seconds * NANOSECONDS_PER_SECOND_F64).round().max(0.0) as u128
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuousSourceCadenceConfig {
    pub cadence_seconds: f64,
    pub close_after_quiet_seconds: f64,
    pub max_open_seconds: f64,
}

impl ContinuousSourceCadenceConfig {
    /// The cadence from the family policy (`None`: the policy has none, which
    /// resolution only allows for families other than `continuous_source`).
    pub fn from_policy(policy: &DetectorFamilyPolicy) -> Option<Self> {
        Some(Self {
            cadence_seconds: policy.cadence_seconds?,
            close_after_quiet_seconds: DEFAULT_CONTINUOUS_SOURCE_CLOSE_AFTER_QUIET_SECONDS,
            max_open_seconds: DEFAULT_CONTINUOUS_SOURCE_MAX_OPEN_SECONDS,
        })
    }
}

impl Default for ContinuousSourceCadenceConfig {
    /// The cadence of the built-in `continuous_source` policy.
    fn default() -> Self {
        let policy = builtin_detector_family_policy(DetectorFamily::ContinuousSource);
        Self::from_policy(&policy).expect("the built-in continuous_source policy has a cadence")
    }
}

/// What the gate's trigger shows on one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContinuousSourceCadenceFrame {
    /// End of the frame on the packet timeline.
    pub audio_ns: u128,
    /// The trigger's level condition holds on this frame, cooldown ignored.
    pub trigger_open_evidence: bool,
    /// Another family's solve opens on this gate on this frame.
    pub other_solve_opened: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuousSourceCadencePhase {
    Closed,
    Open,
    Exhausted,
}

/// The scheduler's answer for one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuousSourceCadenceDecision {
    pub cadence_solve_due: bool,
    /// Phase after the frame.
    pub phase: ContinuousSourceCadencePhase,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateState {
    Closed,
    Open {
        opened_ns: u128,
        last_evidence_ns: u128,
        next_due_ns: u128,
    },
    Exhausted {
        last_evidence_ns: u128,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousSourceCadenceScheduler {
    cadence_ns: u128,
    close_after_quiet_ns: u128,
    max_open_ns: u128,
    state: GateState,
    last_audio_ns: Option<u128>,
}

impl ContinuousSourceCadenceScheduler {
    pub fn new(config: ContinuousSourceCadenceConfig) -> Self {
        Self {
            // A zero cadence would solve every frame; policy validation already
            // requires > 0, the floor only keeps the grid advancing.
            cadence_ns: seconds_to_ns(config.cadence_seconds).max(1),
            close_after_quiet_ns: seconds_to_ns(config.close_after_quiet_seconds),
            max_open_ns: seconds_to_ns(config.max_open_seconds),
            state: GateState::Closed,
            last_audio_ns: None,
        }
    }

    pub fn phase(&self) -> ContinuousSourceCadencePhase {
        match self.state {
            GateState::Closed => ContinuousSourceCadencePhase::Closed,
            GateState::Open { .. } => ContinuousSourceCadencePhase::Open,
            GateState::Exhausted { .. } => ContinuousSourceCadencePhase::Exhausted,
        }
    }

    pub fn observe(&mut self, frame: ContinuousSourceCadenceFrame) -> ContinuousSourceCadenceDecision {
        let now_ns = self.monotonic_now_ns(frame.audio_ns);
        self.last_audio_ns = Some(now_ns);
        self.close_when_quiet_too_long(now_ns);
        let cadence_solve_due = self.advance(ContinuousSourceCadenceFrame {
            audio_ns: now_ns,
            ..frame
        });
        ContinuousSourceCadenceDecision {
            cadence_solve_due,
            phase: self.phase(),
        }
    }

    /// Frames of a cluster buffer arrive per node, so their end times
    /// interleave by a few milliseconds: a small step back is clamped to the
    /// gate's clock. A step back by more than the quiet window is a timeline
    /// re-anchor and resets the gate.
    fn monotonic_now_ns(&mut self, audio_ns: u128) -> u128 {
        let Some(last_ns) = self.last_audio_ns else {
            return audio_ns;
        };
        if audio_ns.saturating_add(self.close_after_quiet_ns) < last_ns {
            self.state = GateState::Closed;
            return audio_ns;
        }
        audio_ns.max(last_ns)
    }

    /// A gap without evidence (quiet frames or no frames) closes the gate
    /// before this frame is judged, so evidence after the gap re-opens it.
    fn close_when_quiet_too_long(&mut self, now_ns: u128) {
        let last_evidence_ns = match self.state {
            GateState::Closed => return,
            GateState::Open {
                last_evidence_ns, ..
            }
            | GateState::Exhausted { last_evidence_ns } => last_evidence_ns,
        };
        if now_ns.saturating_sub(last_evidence_ns) >= self.close_after_quiet_ns.max(1) {
            self.state = GateState::Closed;
        }
    }

    fn advance(&mut self, frame: ContinuousSourceCadenceFrame) -> bool {
        let now_ns = frame.audio_ns;
        let evidence = frame.trigger_open_evidence;
        match &mut self.state {
            GateState::Closed => {
                if evidence {
                    self.state = GateState::Open {
                        opened_ns: now_ns,
                        last_evidence_ns: now_ns,
                        next_due_ns: now_ns + self.cadence_ns,
                    };
                }
                false
            }
            GateState::Exhausted { last_evidence_ns } => {
                if evidence {
                    *last_evidence_ns = now_ns;
                }
                false
            }
            GateState::Open {
                opened_ns,
                last_evidence_ns,
                next_due_ns,
            } => {
                if evidence {
                    *last_evidence_ns = now_ns;
                    if now_ns.saturating_sub(*opened_ns) >= self.max_open_ns {
                        self.state = GateState::Exhausted {
                            last_evidence_ns: now_ns,
                        };
                        return false;
                    }
                }
                if frame.other_solve_opened {
                    *next_due_ns = now_ns + self.cadence_ns;
                    return false;
                }
                if !evidence || now_ns < *next_due_ns {
                    return false;
                }
                while *next_due_ns <= now_ns {
                    *next_due_ns += self.cadence_ns;
                }
                true
            }
        }
    }
}

#[cfg(test)]
#[path = "continuous_source_cadence_tests.rs"]
mod continuous_source_cadence_tests;
