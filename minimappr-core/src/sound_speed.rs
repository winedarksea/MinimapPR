//! The one sound-speed model localization uses: `c = 331.3 + 0.606·T + 0.0124·RH`
//! (T in °C, RH in percent). Python mirror: `minimappr/core/sound_speed.py`;
//! both read `tests/fixtures/sound_speed_cases.json`.
//!
//! The linear form is accurate to ~0.1 m/s over -20..45 °C, which is below the
//! timing error any deployed node achieves. The field-mesh phone path keeps its
//! own ideal-gas law (`mesh::session_settings_application`) because it is driven
//! by a single phone-entered temperature and has its own calibration fixtures.

/// Speed of sound in dry air at 0 °C (m/s).
pub const SOUND_SPEED_AT_ZERO_CELSIUS_DRY_AIR_MPS: f64 = 331.3;
/// Linear temperature slope (m/s per °C).
pub const SOUND_SPEED_TEMPERATURE_SLOPE_MPS_PER_CELSIUS: f64 = 0.606;
/// Linear humidity slope (m/s per percent relative humidity).
pub const SOUND_SPEED_HUMIDITY_SLOPE_MPS_PER_PERCENT: f64 = 0.0124;

/// Assumed conditions when no node reports environment. Python Settings
/// `default_temperature_c` / `default_humidity` share these defaults and are
/// forwarded to the sidecar as `MINIMAPPR_DEFAULT_TEMPERATURE_C` / `_HUMIDITY`.
pub const DEFAULT_AIR_TEMPERATURE_C: f64 = 20.0;
pub const DEFAULT_HUMIDITY_FRACTION: f64 = 0.5;

/// Fixed constant the sidecar used for its no-environment branch and the
/// beamforming/render geometry before the shared model (343.2 m/s, ~20 °C dry
/// air). Kept as the `shared_sound_speed_enabled = false` value so turning the
/// flag off reproduces the old numbers exactly.
pub const LEGACY_FIXED_SOUND_SPEED_MPS: f64 = 343.2;

/// Round constant the bearing-fusion / joint-solver config defaults carry
/// (both languages). Callers always pass a live speed; this is only the
/// struct default, kept unchanged so fixtures built on it stay valid.
pub const LEGACY_ROUND_SOUND_SPEED_MPS: f64 = 343.0;

/// Default of `shared_sound_speed_enabled` (Python
/// `front_end_fidelity_settings.DEFAULT_SHARED_SOUND_SPEED_ENABLED`; both are
/// pinned to `tests/fixtures/sound_speed_cases.json`). On: the no-reading speed
/// is the model at the operator's default air, the same speed Python direct
/// ingest uses, so the two paths no longer disagree by 0.24 %. That matters
/// most where range comes from wavefront curvature. On a ~10 m cluster at
/// 2 km, curvature is ~0.4 cm of path while a 0.24 % speed error is ~2.5 cm.
/// The solver absorbs the error by pulling range in and tilting direction
/// (noise-free model: -1236 m, 0.74 deg; km e2e: 1257 -> 9.5 m). That
/// result holds only when the default air matches the real air. A ~1 C
/// error (0.18 %) is the same order, so such a range is never trustworthy.
pub const DEFAULT_SHARED_SOUND_SPEED_ENABLED: bool = true;

/// No-environment sound speed at the shipped defaults (flag + default air).
pub fn shipped_no_environment_sound_speed_mps() -> f64 {
    no_environment_sound_speed_mps(
        DEFAULT_SHARED_SOUND_SPEED_ENABLED,
        DEFAULT_AIR_TEMPERATURE_C,
        DEFAULT_HUMIDITY_FRACTION,
    )
}

/// Speed of sound (m/s) at `temperature_c` °C and `humidity_fraction`
/// (0..1; clamped, since sensors occasionally report slightly over 100 %).
pub fn speed_of_sound_mps(temperature_c: f64, humidity_fraction: f64) -> f64 {
    let humidity_percent = humidity_fraction.clamp(0.0, 1.0) * 100.0;
    SOUND_SPEED_AT_ZERO_CELSIUS_DRY_AIR_MPS
        + SOUND_SPEED_TEMPERATURE_SLOPE_MPS_PER_CELSIUS * temperature_c
        + SOUND_SPEED_HUMIDITY_SLOPE_MPS_PER_PERCENT * humidity_percent
}

/// f32 front end for the sidecar's f32 audio path. Computes in f64 so both
/// languages round once, at the end.
pub fn speed_of_sound_mps_f32(temperature_c: f32, humidity_fraction: f32) -> f32 {
    speed_of_sound_mps(f64::from(temperature_c), f64::from(humidity_fraction)) as f32
}

/// Speed of sound at the shipped default environment (20 °C, 50 % RH = 344.04 m/s).
pub fn default_environment_sound_speed_mps() -> f64 {
    speed_of_sound_mps(DEFAULT_AIR_TEMPERATURE_C, DEFAULT_HUMIDITY_FRACTION)
}

/// Sound speed to assume when no environment reading exists.
/// `shared_sound_speed_enabled = true`: the model at the forwarded default
/// conditions, so the sidecar agrees with Python direct ingest (which already
/// evaluates the model at Settings defaults). `false`: the legacy fixed 343.2.
pub fn no_environment_sound_speed_mps(
    shared_sound_speed_enabled: bool,
    default_temperature_c: f64,
    default_humidity_fraction: f64,
) -> f64 {
    if shared_sound_speed_enabled {
        speed_of_sound_mps(default_temperature_c, default_humidity_fraction)
    } else {
        LEGACY_FIXED_SOUND_SPEED_MPS
    }
}

#[cfg(test)]
#[path = "sound_speed_tests.rs"]
mod tests;
