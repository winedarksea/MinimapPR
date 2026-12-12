//! Round-robin classification inside chirp-ranged clumps.

/// Round-robin classification inside chirp-ranged clumps. Off in practice
/// unless a phone is warm: with every member cool the host deals no rota and
/// every phone classifies every window (two phones skipping one call costs
/// more than the duplicate inference saves).
#[derive(Debug, Clone, PartialEq)]
pub struct ClassificationRotaConfig {
    /// Master switch: false means the host never deals a rota, even when hot.
    pub enabled: bool,
    /// Plan: "within a few metres".
    pub clump_radius_m: f64,
    pub slot_duration_ms: u32,
    /// A window starting this close to a slot boundary is classified by both
    /// neighbouring slots' owners. Clump members start their windows at
    /// slightly different reference times (propagation across the clump,
    /// clock-model error, Stage-1 trigger jitter); without the overlap a call
    /// landing 4.499 s on one phone and 4.501 s on the other is skipped by both.
    pub slot_boundary_margin_ms: u32,
    /// A member reporting heartbeat headroom below this is warm: the host
    /// deals a rota to its clump. Must sit above the node's Mic-only trip
    /// (`ThermalConfig::node_mic_only_below_headroom`), so sharing duty
    /// starts before a phone has to stop classifying altogether.
    pub deal_below_thermal_headroom: f32,
    /// A warm member counts as cool again only at or above this (hysteresis,
    /// so a phone hovering near the deal threshold does not flap the rota).
    pub withdraw_at_or_above_thermal_headroom: f32,
}

impl Default for ClassificationRotaConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            clump_radius_m: 3.0,
            slot_duration_ms: 1_500,
            slot_boundary_margin_ms: 200,
            deal_below_thermal_headroom: 0.6,
            withdraw_at_or_above_thermal_headroom: 0.7,
        }
    }
}
