//! Thermal Mic-only latch with hysteresis: a node stops classifying below
//! `node_mic_only_below_headroom` and resumes only after headroom has stayed
//! at or above `node_mic_only_recover_above_headroom` for
//! `node_mic_only_recover_hold_ms`. The gap between the two thresholds and
//! the hold keep a phone hovering near the trip point from flapping its
//! duty (and the host's rota) on every headroom sample.
//!
//! Only a thermal latch recovers here. A node without a classifier never
//! latches, and a hotspot host's `ShedClassification` stays sticky (whether
//! and when a host takes duty back is a separate decision).

use super::config::ThermalConfig;
use super::MeshMilliseconds;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ThermalLatchTransition {
    /// Headroom fell below the trip point: stop classifying.
    Latched,
    /// Headroom held above the recovery point long enough: classify again.
    Recovered,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct ThermalMicOnlyLatch {
    latched: bool,
    /// First headroom sample of the current unbroken cool run.
    cool_since_ms: Option<MeshMilliseconds>,
}

impl ThermalMicOnlyLatch {
    /// Feed one headroom sample. `may_latch` is false when the node is
    /// already Mic-only for another reason, so a no-classifier phone never
    /// reports a thermal change it cannot recover from.
    pub(super) fn observe(
        &mut self,
        headroom: f32,
        now_ms: MeshMilliseconds,
        thermal: &ThermalConfig,
        may_latch: bool,
    ) -> Option<ThermalLatchTransition> {
        if !self.latched {
            if may_latch && headroom < thermal.node_mic_only_below_headroom {
                self.latched = true;
                self.cool_since_ms = None;
                return Some(ThermalLatchTransition::Latched);
            }
            return None;
        }
        if headroom < thermal.node_mic_only_recover_above_headroom {
            // Any warm sample restarts the hold: "held for" means unbroken.
            self.cool_since_ms = None;
            return None;
        }
        let cool_since_ms = *self.cool_since_ms.get_or_insert(now_ms);
        if now_ms.saturating_sub(cool_since_ms) < thermal.node_mic_only_recover_hold_ms {
            return None;
        }
        self.latched = false;
        self.cool_since_ms = None;
        Some(ThermalLatchTransition::Recovered)
    }

    /// A non-thermal cause took over (`ShedClassification`): never auto-recover.
    pub(super) fn release_to_sticky_cause(&mut self) {
        self.latched = false;
        self.cool_since_ms = None;
    }
}
