//! Canonical `range_projection_mode` vocabulary. Every localization result tags
//! how the radial (range) axis was resolved so downstream consumers can apply a
//! uniform observability/confidence haircut. Mirrors the Python implementation
//! in the MinimapPR server.

/// Range observed from the data (well-conditioned grid / TDOA fit).
pub const RANGE_REFINED: &str = "range_refined";

/// Range unobservable: the estimate is dominated by the far-field prior rather
/// than the measurements.
pub const RANGE_ASYMPTOTIC: &str = "range_asymptotic";

/// Estimate clamped at the search-grid boundary; range is likewise not
/// observable from the data.
pub const RANGE_BOUNDARY: &str = "range_boundary";

/// Bearing is well-determined; position is projected along the bearing ray at
/// the far-field default range. The radial (range) axis is NOT observed —
/// the covariance is explicitly elongated along the bearing ray. Confidence
/// reflects bearing quality and is NOT penalised by the full unobservable cap.
/// Emitted instead of RANGE_ASYMPTOTIC only when the solve spans more than one
/// array and the bearing is well determined (SRP: direction-fit residual gate;
/// Cartesian: bearing condition-number gate). A single array keeps
/// RANGE_ASYMPTOTIC (see [`far_field_bearing_mode`]).
pub const RANGE_BEARING_PROJECTED: &str = "range_bearing_projected";

/// Confidence/observability caps applied when the range axis is unobservable.
/// RANGE_ASYMPTOTIC / RANGE_BOUNDARY
/// receive the harsh cap (range AND bearing both uncertain); RANGE_BEARING_PROJECTED
/// keeps a high confidence cap (bearing is well-observed) while still driving range
/// observability to the floor.
pub const UNOBSERVABLE_CONFIDENCE_CAP: f32 = 0.20;
pub const UNOBSERVABLE_RANGE_OBSERVABILITY_CAP: f32 = 0.05;
pub const BEARING_PROJECTED_CONFIDENCE_CAP: f32 = 0.85;
pub const BEARING_PROJECTED_RANGE_OBSERVABILITY_CAP: f32 = 0.05;

/// Returns true when the range axis is not observable for `mode`. NOTE: this is
/// true for RANGE_BEARING_PROJECTED as well — its *range* is unobservable — but
/// its confidence cap is the gentle bearing cap, not the harsh unobservable one.
/// Use `confidence_cap_for_mode` to apply the correct, mode-specific cap.
#[allow(dead_code)]
pub fn is_unobservable(mode: Option<&str>) -> bool {
    matches!(
        mode,
        Some(RANGE_ASYMPTOTIC) | Some(RANGE_BOUNDARY) | Some(RANGE_BEARING_PROJECTED)
    )
}

/// Confidence cap for `mode`, or `None` when the range is observable (no cap).
/// RANGE_BEARING_PROJECTED gets the gentle bearing cap; the other unobservable
/// modes get the harsh cap. The caps match the MinimapPR server's Python haircut.
pub fn confidence_cap_for_mode(mode: Option<&str>) -> Option<f32> {
    match mode {
        Some(RANGE_ASYMPTOTIC) | Some(RANGE_BOUNDARY) => Some(UNOBSERVABLE_CONFIDENCE_CAP),
        Some(RANGE_BEARING_PROJECTED) => Some(BEARING_PROJECTED_CONFIDENCE_CAP),
        _ => None,
    }
}

/// Mode for a well-observed bearing whose range is unobservable. One array's 3D
/// far-field fix stays RANGE_ASYMPTOTIC (bearing-only), because promoting it
/// would show as localized and feed a tracker a point at the placeholder range
/// along the ray. Several arrays still promote.
pub fn far_field_bearing_mode(single_array: bool) -> &'static str {
    if single_array {
        RANGE_ASYMPTOTIC
    } else {
        RANGE_BEARING_PROJECTED
    }
}

/// Cone radial std: at least this multiple of the solved (placeholder) range…
pub const CONE_RADIAL_STD_RANGE_MULTIPLIER: f64 = 4.0;
/// …and at least this many metres (the default of the configurable floor:
/// `SrpPhatConfig::cone_radial_std_floor_m`,
/// `CartesianTdoaSolveRequest::cone_radial_std_floor_m`).
pub const CONE_RADIAL_STD_FLOOR_M: f64 = 200.0;

/// Loosest of 4x the placeholder range, the range prior's std and 200 m
/// (matches the Python implementation).
pub fn bearing_cone_radial_std_m(solved_range_m: f64, prior_radial_std_m: f64) -> f64 {
    bearing_cone_radial_std_with_floor_m(solved_range_m, prior_radial_std_m, CONE_RADIAL_STD_FLOOR_M)
}

/// [`bearing_cone_radial_std_m`] with a caller-chosen floor in place of
/// [`CONE_RADIAL_STD_FLOOR_M`]. The fixed 200 m floor makes a 1 m array's
/// bearing-only radial std at least 200 m whatever its geometry, which pins
/// `radial_observability` near zero.
pub fn bearing_cone_radial_std_with_floor_m(
    solved_range_m: f64,
    prior_radial_std_m: f64,
    radial_std_floor_m: f64,
) -> f64 {
    (solved_range_m * CONE_RADIAL_STD_RANGE_MULTIPLIER)
        .max(prior_radial_std_m)
        .max(radial_std_floor_m)
}

/// True when every channel sits on one array: `None` (no membership) is one
/// array, as in the band policy and `SolveChannelConstraints`.
pub fn channels_span_single_array(channels: &[usize], array_index_by_channel: Option<&[usize]>) -> bool {
    let Some(array_index_by_channel) = array_index_by_channel else {
        return true;
    };
    let mut arrays = channels
        .iter()
        .map(|channel| array_index_by_channel.get(*channel).copied().unwrap_or(usize::MAX - *channel));
    match arrays.next() {
        Some(first) => arrays.all(|array| array == first),
        None => true,
    }
}

/// Amplitude/SNR-informed range prior. Derives a projection distance
/// from the received level via inverse-square spreading:
///
/// ```text
/// r = 10 ^ ((L_ref - L_recv) / 20)
/// ```
///
/// clamped to `[min_range_m, max_range_m]`. Returns `(range_m, was_clamped)`.
pub fn amplitude_range_prior_m(
    received_level_db: f32,
    reference_source_level_db: f32,
    min_range_m: f32,
    max_range_m: f32,
) -> (f32, bool) {
    let lo = min_range_m.max(0.0);
    let hi = max_range_m.max(lo);
    if !received_level_db.is_finite() {
        return (lo, true);
    }
    let raw_range_m = 10f32.powf((reference_source_level_db - received_level_db) / 20.0);
    let clamped_range_m = raw_range_m.clamp(lo, hi);
    let was_clamped = !(lo <= raw_range_m && raw_range_m <= hi);
    (clamped_range_m, was_clamped)
}

/// Range-observability cap for `mode`, or `None` when the range is observable.
pub fn range_observability_cap_for_mode(mode: Option<&str>) -> Option<f32> {
    match mode {
        Some(RANGE_ASYMPTOTIC) | Some(RANGE_BOUNDARY) => Some(UNOBSERVABLE_RANGE_OBSERVABILITY_CAP),
        Some(RANGE_BEARING_PROJECTED) => Some(BEARING_PROJECTED_RANGE_OBSERVABILITY_CAP),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_array_far_field_bearing_is_asymptotic_and_networks_promote() {
        assert_eq!(far_field_bearing_mode(true), RANGE_ASYMPTOTIC);
        assert_eq!(far_field_bearing_mode(false), RANGE_BEARING_PROJECTED);
        assert!(channels_span_single_array(&[0, 1, 2, 3], None));
        assert!(channels_span_single_array(&[0, 1, 2, 3], Some(&[2, 2, 2, 2])));
        assert!(!channels_span_single_array(&[0, 1, 4], Some(&[0, 0, 0, 0, 1])));
        // A channel with no array entry is its own array.
        assert!(!channels_span_single_array(&[0, 7], Some(&[0, 0])));
    }

    #[test]
    fn cone_radial_std_takes_the_loosest_term() {
        assert_eq!(bearing_cone_radial_std_m(10.0, 50.0), 200.0);
        assert_eq!(bearing_cone_radial_std_m(100.0, 50.0), 400.0);
        assert_eq!(bearing_cone_radial_std_m(10.0, 900.0), 900.0);
        assert_eq!(bearing_cone_radial_std_with_floor_m(10.0, 20.0, 5.0), 40.0);
        assert_eq!(bearing_cone_radial_std_with_floor_m(1.0, 2.0, 25.0), 25.0);
    }

    #[test]
    fn amplitude_prior_inverse_square_table() {
        // 20 dB below reference → 10× farther.
        let (r, clamped) = amplitude_range_prior_m(80.0, 100.0, 5.0, 1000.0);
        assert!((r - 10.0).abs() < 1e-3, "got {r}");
        assert!(!clamped);
        // 40 dB below reference → 100× = clamped up would be 100 (within band).
        let (r, clamped) = amplitude_range_prior_m(60.0, 100.0, 5.0, 1000.0);
        assert!((r - 100.0).abs() < 1e-2, "got {r}");
        assert!(!clamped);
        // At reference level → 1 m, clamped up to the 5 m floor.
        let (r, clamped) = amplitude_range_prior_m(100.0, 100.0, 5.0, 1000.0);
        assert!((r - 5.0).abs() < 1e-6, "got {r}");
        assert!(clamped);
        // 60 dB below → 1000 m at the ceiling boundary (within → not clamped).
        let (r, clamped) = amplitude_range_prior_m(40.0, 100.0, 5.0, 1000.0);
        assert!((r - 1000.0).abs() < 1e-1, "got {r}");
        assert!(!clamped);
        // Way below → clamped to ceiling.
        let (r, clamped) = amplitude_range_prior_m(0.0, 100.0, 5.0, 1000.0);
        assert!((r - 1000.0).abs() < 1e-6, "got {r}");
        assert!(clamped);
    }

    #[test]
    fn amplitude_prior_non_finite_falls_back_to_floor() {
        let (r, clamped) = amplitude_range_prior_m(f32::NAN, 100.0, 5.0, 1000.0);
        assert!((r - 5.0).abs() < 1e-6);
        assert!(clamped);
    }
}
