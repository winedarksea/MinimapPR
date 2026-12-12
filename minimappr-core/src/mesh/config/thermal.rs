//! Thermal headroom thresholds.

use crate::mesh::MeshMilliseconds;

/// Thermal headroom thresholds (1 = cool, 0 = throttling imminent).
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalConfig {
    pub node_mic_only_below_headroom: f32,
    /// A thermal Mic-only latch clears only at or above this (hysteresis
    /// band above `node_mic_only_below_headroom`, so it cannot flap).
    pub node_mic_only_recover_above_headroom: f32,
    /// ...and only once headroom has stayed there this long without a dip.
    pub node_mic_only_recover_hold_ms: MeshMilliseconds,
    pub host_relief_below_headroom: f32,
    /// A handover target must be at least this cool.
    pub successor_minimum_headroom: f32,
}

impl Default for ThermalConfig {
    fn default() -> Self {
        Self {
            node_mic_only_below_headroom: 0.35,
            node_mic_only_recover_above_headroom: 0.55,
            node_mic_only_recover_hold_ms: 60_000,
            host_relief_below_headroom: 0.25,
            successor_minimum_headroom: 0.5,
        }
    }
}
