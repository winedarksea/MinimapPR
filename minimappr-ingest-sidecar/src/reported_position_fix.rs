//! Sidecar policy for the firmware's MMB3 `0x0080 position_fix` section
//! (plan 4I), mirroring Python `minimappr/core/reported_position_fix.py`;
//! both read `tests/fixtures/reported_position_fix_policy_cases.json`.
//!
//! With the policy on and a section on the packet: the section's f64 lat/lon
//! replace the legacy f32 header, sigma = max(horizontal accuracy, HDOP x
//! UERE) becomes the reported-GPS 1-sigma, a no-fix section leaves the node
//! untrusted (node-local) whatever the header says, a pushed stationary
//! estimate's spread is floored, and the heading firmware baked into the
//! sensor offsets is undone under an operator orientation override. Off, or
//! no section, every path is the legacy one.

use serde::Deserialize;

use crate::localization_solve_config::LocalizationSolveConfig;

/// `node_context.node.metadata` key the frame decoder stores the section
/// under, with the field names of `tests/fixtures/mmb3_frame_section_parity_cases.json`.
/// The decoder's own constant, so writer and reader cannot drift apart.
pub const POSITION_FIX_NODE_CONTEXT_KEY: &str = crate::envelope::REPORTED_POSITION_FIX_METADATA_KEY;

/// One decoded `0x0080` section; `None` = that field's flag was clear.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct ReportedPositionFixSection {
    #[serde(default)]
    pub latitude_deg: Option<f64>,
    #[serde(default)]
    pub longitude_deg: Option<f64>,
    #[serde(default)]
    pub altitude_msl_m: Option<f64>,
    #[serde(default)]
    pub hdop: Option<f64>,
    #[serde(default)]
    pub horizontal_accuracy_m: Option<f64>,
    #[serde(default)]
    pub satellites_used: Option<u8>,
    #[serde(default)]
    pub gga_fix_quality: Option<u8>,
    #[serde(default)]
    pub baked_heading_deg: Option<f64>,
}

impl ReportedPositionFixSection {
    /// The wire writes lat/lon only with flag 0x01 (fix).
    pub fn has_fix(&self) -> bool {
        self.latitude_deg.is_some() && self.longitude_deg.is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReportedPositionFixPolicy {
    pub enabled: bool,
    /// User-equivalent range error (m): HDOP x UERE is the 1-sigma when the
    /// receiver states no accuracy of its own (default NMEA).
    pub gps_uere_m: f64,
    /// Lower bound on a pushed stationary estimate's spread: the KDE reports
    /// ~0 for one sample or quantised identical fixes.
    pub stationary_position_std_floor_m: f64,
}

impl Default for ReportedPositionFixPolicy {
    /// Python `ReportedPositionFixPolicy()` defaults.
    fn default() -> Self {
        Self {
            enabled: false,
            gps_uere_m: 5.0,
            stationary_position_std_floor_m: 0.5,
        }
    }
}

impl ReportedPositionFixPolicy {
    pub fn from_solve_config(config: &LocalizationSolveConfig) -> Self {
        Self {
            enabled: config.reported_position_fix_enabled,
            gps_uere_m: config.position_fix_gps_uere_m,
            stationary_position_std_floor_m: config.position_fix_stationary_std_floor_m,
        }
    }
}

/// Geodetic position + 1-sigma the packet's own report contributes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectiveReportedFix {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub alt_m: f64,
    pub reported_accuracy_m: Option<f64>,
}

/// max(stated accuracy, HDOP x UERE); `None` when neither is reported.
pub fn reported_horizontal_sigma_m(
    section: &ReportedPositionFixSection,
    gps_uere_m: f64,
) -> Option<f64> {
    [
        section.horizontal_accuracy_m,
        section.hdop.map(|hdop| hdop * gps_uere_m),
    ]
    .into_iter()
    .flatten()
    .filter(|sigma| sigma.is_finite())
    .reduce(f64::max)
}

/// The section's fix when present (`None` = no fix: untrusted); a section
/// without the altitude flag (2D fix) keeps the header altitude.
pub fn effective_fix_from_section(
    section: &ReportedPositionFixSection,
    header_alt_m: f64,
    policy: &ReportedPositionFixPolicy,
) -> Option<EffectiveReportedFix> {
    let (Some(lat_deg), Some(lon_deg)) = (section.latitude_deg, section.longitude_deg) else {
        return None;
    };
    Some(EffectiveReportedFix {
        lat_deg,
        lon_deg,
        alt_m: section.altitude_msl_m.unwrap_or(header_alt_m),
        reported_accuracy_m: reported_horizontal_sigma_m(section, policy.gps_uere_m),
    })
}

pub fn floored_stationary_position_std_m(
    position_std_m: Option<f64>,
    policy: &ReportedPositionFixPolicy,
) -> Option<f64> {
    if !policy.enabled {
        return position_std_m;
    }
    position_std_m.map(|std_m| std_m.max(policy.stationary_position_std_floor_m))
}

/// Rotation by -theta about body z: the inverse of firmware's
/// `x' = x cos - y sin, y' = x sin + y cos` (pure yaw psi = `[cos psi/2, 0, 0, sin psi/2]`).
pub fn baked_heading_derotation_quaternion_wxyz(baked_heading_deg: f64) -> [f64; 4] {
    let half_angle_rad = -baked_heading_deg.to_radians() / 2.0;
    [half_angle_rad.cos(), 0.0, 0.0, half_angle_rad.sin()]
}

/// Hamilton product `outer * inner`: applies `inner` first, then `outer`.
pub fn compose_body_to_world_quaternions_wxyz(outer: [f64; 4], inner: [f64; 4]) -> [f64; 4] {
    let [w1, x1, y1, z1] = outer;
    let [w2, x2, y2, z2] = inner;
    [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
}

/// `node_context.node.metadata.reported_position_fix`; `None` when absent. A section
/// that does not parse is a decoder bug: it is reported and treated as absent
/// (the legacy header still places the node exactly as before the section).
pub fn position_fix_section_from_node_context(
    node: &serde_json::Value,
) -> Option<ReportedPositionFixSection> {
    let raw_section = node
        .get("metadata")?
        .get(POSITION_FIX_NODE_CONTEXT_KEY)
        .filter(|section| !section.is_null())?;
    match serde_json::from_value::<ReportedPositionFixSection>(raw_section.clone()) {
        Ok(section) => Some(section),
        Err(error) => {
            tracing::warn!(%error, "node_context position_fix section does not parse; ignoring it");
            None
        }
    }
}

#[cfg(test)]
#[path = "reported_position_fix_tests.rs"]
mod reported_position_fix_tests;
