//! Criteria for E8's four claim axes (heard, directed, bounded range, height)
//! and the layout-shape classes the per-axis coverage is sliced by. Every
//! threshold the claim scoring uses lives here (`docs/point_network_bakeoff.md`,
//! "Claim axes").

use crate::bakeoff_scenes::BakeoffScene;

#[derive(Debug, Clone, PartialEq)]
pub struct ClaimScoringConfig {
    /// A trigger is a heard detection of the call sounding nearest it; one
    /// further than this from every call's direct-path interval at its node
    /// is a spurious detection (heard overclaim).
    pub heard_attribution_tolerance_s: f64,
    /// A bearing claim is correct when its azimuth from the layout centroid is
    /// within this of the truth's (or its horizontal error is within the
    /// recall gate, which covers sources near the centroid where azimuth is
    /// ill-conditioned).
    pub bearing_tolerance_deg: f64,
    /// Range (a bounded horizontal position) is geometrically observable for a
    /// heard call when the layout has at least this many nodes (two
    /// independent TDOAs plus a height band fix a horizontal point), is not
    /// near-collinear, and the source is inside
    /// `range_observable_max_centroid_distance_aperture_multiple` × aperture
    /// of the layout centroid (beyond it wavefront curvature across the
    /// layout no longer bounds range).
    pub range_observable_minimum_node_count: usize,
    pub range_observable_max_centroid_distance_aperture_multiple: f64,
    /// Layout is near-collinear when the minor/major std of its measured
    /// horizontal node positions is below this.
    pub collinear_minor_to_major_std_ratio: f64,
    /// Height is geometrically observable only when the layout's vertical node
    /// std reaches this fraction of its major horizontal std (a coplanar
    /// layout sees height only through the mirror-ambiguous curvature term).
    pub height_observable_vertical_to_horizontal_std_ratio: f64,
    /// A published fix claims a height when its stated vertical half-width at
    /// `ScoringConfig::coverage_confidence_level` is at most this; wider
    /// spans ground to treetop and says nothing about height.
    pub height_claim_max_half_width_m: f64,
    /// Radial/tangential axes are undefined for a source closer than this
    /// fraction of the aperture to the centroid (its direction is noise).
    pub radial_axis_minimum_centroid_distance_aperture_fraction: f64,
}

impl Default for ClaimScoringConfig {
    fn default() -> Self {
        Self {
            heard_attribution_tolerance_s: 0.1,
            bearing_tolerance_deg: 10.0,
            range_observable_minimum_node_count: 3,
            range_observable_max_centroid_distance_aperture_multiple: 1.0,
            collinear_minor_to_major_std_ratio: 0.25,
            height_observable_vertical_to_horizontal_std_ratio: 0.1,
            height_claim_max_half_width_m: 20.0,
            radial_axis_minimum_centroid_distance_aperture_fraction: 1.0e-3,
        }
    }
}

/// Two-sided standard-normal quantile at `confidence_level` (0.95 → 1.959964):
/// the per-axis coverage bound on |e·u| / √(uᵀSu), i.e. √χ²₁(level). Acklam's
/// rational approximation (relative error < 1.2e-9); the crate has no special
/// functions dependency.
pub fn two_sided_normal_quantile(confidence_level: f64) -> f64 {
    standard_normal_quantile(0.5 * (1.0 + confidence_level))
}

const ACKLAM_A: [f64; 6] = [-3.969_683_028_665_376e1, 2.209_460_984_245_205e2, -2.759_285_104_469_687e2, 1.383_577_518_672_690e2, -3.066_479_806_614_716e1, 2.506_628_277_459_239];
const ACKLAM_B: [f64; 5] = [-5.447_609_879_822_406e1, 1.615_858_368_580_409e2, -1.556_989_798_598_866e2, 6.680_131_188_771_972e1, -1.328_068_155_288_572e1];
const ACKLAM_C: [f64; 6] = [-7.784_894_002_430_293e-3, -3.223_964_580_411_365e-1, -2.400_758_277_161_838, -2.549_732_539_343_734, 4.374_664_141_464_968, 2.938_163_982_698_783];
const ACKLAM_D: [f64; 4] = [7.784_695_709_041_462e-3, 3.224_671_290_700_398e-1, 2.445_134_137_142_996, 3.754_408_661_907_416];
const ACKLAM_LOWER_TAIL_BREAK: f64 = 0.024_25;

fn standard_normal_quantile(probability: f64) -> f64 {
    let polynomial = |coefficients: &[f64], x: f64| coefficients.iter().fold(0.0, |sum, coefficient| sum * x + coefficient);
    let tail = |p: f64| {
        let q = (-2.0 * p.ln()).sqrt();
        polynomial(&ACKLAM_C, q) / (polynomial(&ACKLAM_D, q) * q + 1.0)
    };
    if probability < ACKLAM_LOWER_TAIL_BREAK {
        tail(probability)
    } else if probability > 1.0 - ACKLAM_LOWER_TAIL_BREAK {
        -tail(1.0 - probability)
    } else {
        let q = probability - 0.5;
        let r = q * q;
        polynomial(&ACKLAM_A, r) * q / (polynomial(&ACKLAM_B, r) * r + 1.0)
    }
}

/// Shape of the measured node layout (what the server knows).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LayoutShape {
    /// Horizontal spread close to a line (or none): range and the cross-line side are weak.
    NearCollinear,
    /// Horizontally 2D, vertically flat: height is not observed.
    Coplanar,
    /// Enough vertical spread to observe height.
    Volumetric,
}

impl LayoutShape {
    pub const ALL: [LayoutShape; 3] = [Self::NearCollinear, Self::Coplanar, Self::Volumetric];

    pub fn label(self) -> &'static str {
        match self {
            Self::NearCollinear => "near-collinear",
            Self::Coplanar => "coplanar",
            Self::Volumetric => "volumetric",
        }
    }
}

/// Horizontal (major, minor) and vertical std of the measured node positions.
pub fn layout_spread_std_m(scene: &BakeoffScene) -> (f64, f64, f64) {
    let positions = scene.measured_positions_m();
    let count = positions.len().max(1) as f64;
    let mean: [f64; 3] = std::array::from_fn(|axis| positions.iter().map(|position| position[axis]).sum::<f64>() / count);
    let moment = |a: usize, b: usize| positions.iter().map(|position| (position[a] - mean[a]) * (position[b] - mean[b])).sum::<f64>() / count;
    let (xx, yy, xy, zz) = (moment(0, 0), moment(1, 1), moment(0, 1), moment(2, 2));
    // Closed-form eigenvalues of the 2×2 horizontal scatter.
    let half_trace = 0.5 * (xx + yy);
    let half_gap = (0.25 * (xx - yy).powi(2) + xy * xy).sqrt();
    ((half_trace + half_gap).max(0.0).sqrt(), (half_trace - half_gap).max(0.0).sqrt(), zz.max(0.0).sqrt())
}

pub fn layout_shape(scene: &BakeoffScene, config: &ClaimScoringConfig) -> LayoutShape {
    let (major_std_m, minor_std_m, vertical_std_m) = layout_spread_std_m(scene);
    // No horizontal spread at all is degenerate: no horizontal geometry, and
    // no scale against which height spread could count as volumetric.
    if major_std_m <= 0.0 || minor_std_m < config.collinear_minor_to_major_std_ratio * major_std_m {
        LayoutShape::NearCollinear
    } else if vertical_std_m < config.height_observable_vertical_to_horizontal_std_ratio * major_std_m {
        LayoutShape::Coplanar
    } else {
        LayoutShape::Volumetric
    }
}

/// Measured-layout centroid: the frame bearings and radial/tangential axes are taken in.
pub fn measured_layout_centroid_m(scene: &BakeoffScene) -> [f64; 3] {
    let positions = scene.measured_positions_m();
    std::array::from_fn(|axis| positions.iter().map(|position| position[axis]).sum::<f64>() / positions.len() as f64)
}
