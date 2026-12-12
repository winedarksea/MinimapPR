//! Round-robin classification inside chirp-ranged clumps.

/// Round-robin classification inside chirp-ranged clumps.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassificationRotaConfig {
    pub enabled: bool,
    /// Plan: "within a few metres".
    pub clump_radius_m: f64,
    pub slot_duration_ms: u32,
}

impl Default for ClassificationRotaConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            clump_radius_m: 3.0,
            slot_duration_ms: 1_500,
        }
    }
}
