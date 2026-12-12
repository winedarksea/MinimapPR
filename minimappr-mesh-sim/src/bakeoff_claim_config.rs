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
    /// chi-square(1 dof) quantile at `ScoringConfig::coverage_confidence_level`:
    /// the per-axis (radial, tangential, vertical) coverage threshold on
    /// (e·u)² / (uᵀ S u). Its square root is the normal quantile.
    pub axis_coverage_chi_square_threshold: f64,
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
            axis_coverage_chi_square_threshold: 3.841_458_820_694_124,
        }
    }
}

/// Shape of the measured node layout (what the server knows).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LayoutShape {
    /// Horizontal spread close to a line: range and the cross-line side are weak.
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
    if minor_std_m < config.collinear_minor_to_major_std_ratio * major_std_m {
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
