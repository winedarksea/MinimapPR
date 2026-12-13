//! The one sound-speed model localization uses: `c = 331.3 + 0.606·T + 0.0124·RH`
//! (T in °C, RH in percent, i.e. 50 for half-saturated air). The public
//! functions take humidity as a fraction 0..1 and convert. Mirrors the Python
//! implementation in the MinimapPR server.
//!
//! The linear form runs about 0.2 m/s above the ideal-gas dry-air law
//! `331.3·sqrt(1 + T/273.15)` at 20 °C (about 0.5 m/s at 30 °C and 1 m/s at
//! 45 °C), i.e. 0.06-0.3 %. The phone-mesh path uses its own ideal-gas model
//! because it is driven by a single phone-entered temperature.

/// Speed of sound in dry air at 0 °C (m/s).
pub const SOUND_SPEED_AT_ZERO_CELSIUS_DRY_AIR_MPS: f64 = 331.3;
/// Linear temperature slope (m/s per °C).
pub const SOUND_SPEED_TEMPERATURE_SLOPE_MPS_PER_CELSIUS: f64 = 0.606;
/// Linear humidity slope (m/s per percent relative humidity).
pub const SOUND_SPEED_HUMIDITY_SLOPE_MPS_PER_PERCENT: f64 = 0.0124;

/// Assumed conditions when no node reports environment (20 °C, 50 % RH).
pub const DEFAULT_AIR_TEMPERATURE_C: f64 = 20.0;
pub const DEFAULT_HUMIDITY_FRACTION: f64 = 0.5;

/// Fixed pre-model constant (343.2 m/s, ~20 °C dry air), used when the shared
/// model is disabled so older results reproduce exactly.
pub const LEGACY_FIXED_SOUND_SPEED_MPS: f64 = 343.2;

/// Round constant used as the default in bearing-fusion and joint-solver
/// configs. Callers should pass a live speed; this is only the struct default.
pub const LEGACY_ROUND_SOUND_SPEED_MPS: f64 = 343.0;

/// Default of `shared_sound_speed_enabled`. On: the no-reading speed comes from
/// the model at the default air conditions rather than a fixed constant, so all
/// ingest paths agree (they otherwise differ by 0.24 %). That matters most where
/// range comes from wavefront curvature, since a speed error is absorbed as a
/// range and direction error. It holds only if the default air matches the real
/// air: a ~1 °C error (0.18 %) is the same order, so such a range is never
/// trustworthy.
pub const DEFAULT_SHARED_SOUND_SPEED_ENABLED: bool = true;

/// No-environment sound speed at the shipped defaults (flag + default air).
pub fn shipped_no_environment_sound_speed_mps() -> f64 {
    no_environment_sound_speed_mps(
        DEFAULT_SHARED_SOUND_SPEED_ENABLED,
        DEFAULT_AIR_TEMPERATURE_C,
        DEFAULT_HUMIDITY_FRACTION,
    )
}

/// Speed of sound in m/s at `temperature_c` (°C) and `humidity_fraction`
/// (relative humidity as a fraction, 0..1, where 0.5 = 50 %).
///
/// Humidity is clamped to 0..1 because sensors occasionally report slightly
/// over 100 %. Passing percent by mistake (`50.0`) is therefore silently treated
/// as 100 %.
pub fn speed_of_sound_mps(temperature_c: f64, humidity_fraction: f64) -> f64 {
    let humidity_percent = humidity_fraction.clamp(0.0, 1.0) * 100.0;
    SOUND_SPEED_AT_ZERO_CELSIUS_DRY_AIR_MPS
        + SOUND_SPEED_TEMPERATURE_SLOPE_MPS_PER_CELSIUS * temperature_c
        + SOUND_SPEED_HUMIDITY_SLOPE_MPS_PER_PERCENT * humidity_percent
}

/// f32 front end for f32 audio paths (same units as [`speed_of_sound_mps`]).
/// Computes in f64 and rounds once, at the end.
pub fn speed_of_sound_mps_f32(temperature_c: f32, humidity_fraction: f32) -> f32 {
    speed_of_sound_mps(f64::from(temperature_c), f64::from(humidity_fraction)) as f32
}

/// Speed of sound at the default environment (20 °C, 50 % RH = 344.04 m/s).
pub fn default_environment_sound_speed_mps() -> f64 {
    speed_of_sound_mps(DEFAULT_AIR_TEMPERATURE_C, DEFAULT_HUMIDITY_FRACTION)
}

/// Sound speed to assume when no environment reading exists.
/// `shared_sound_speed_enabled = true`: the model at the given default
/// conditions. `false`: the legacy fixed 343.2.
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
