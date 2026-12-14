//! Microphone geometry of the Sirith sensor nodes (MinimapPR's reference
//! hardware): a 4-mic tetrahedral array and a 5-mic planar array.
//!
//! Offsets are metres in the node's body frame. These constants are the
//! reference layout for the tetrahedral and planar render / SRP paths and their
//! test vectors; for your own hardware pass your array's offsets directly to
//! [`crate::srp_phat`] or [`crate::srp_layout`] instead.

/// Sirith tetrahedral mic positions [MK1, MK2, MK3, MK4], relative to MK3
/// (the board origin), not the array centroid.
pub const SIRITH_MIC_POSITIONS_M: [[f32; 3]; 4] = [
    [0.0, 0.050, 0.0],
    [0.0433, 0.025, 0.0],
    [0.0, 0.0, 0.0],
    [0.02165, 0.025, 0.04082],
];

/// Corner radius of the Sirith planar array in metres (matches the firmware).
pub const SIRITH_PLANAR_CORNER_RADIUS_M: f32 = 0.025;

/// Sirith planar 5-mic body-frame offsets in metres, matching the firmware's
/// channel order:
/// ch0..ch3 = corners NE, NW, SW, SE on a 25 mm circle, ch4 = centre; all z = 0.
pub const SIRITH_PLANAR_MIC_OFFSETS_M: [[f32; 3]; 5] = {
    let corner_xy_m = SIRITH_PLANAR_CORNER_RADIUS_M * std::f32::consts::FRAC_1_SQRT_2;
    [
        [corner_xy_m, corner_xy_m, 0.0],
        [-corner_xy_m, corner_xy_m, 0.0],
        [-corner_xy_m, -corner_xy_m, 0.0],
        [corner_xy_m, -corner_xy_m, 0.0],
        [0.0, 0.0, 0.0],
    ]
};
