//! Rigid layout of a group of phones (or other nodes) from pairwise distances,
//! placed on the map. Part of Field Mode, MinimapPR's mode in which a few
//! phones form an ad-hoc microphone network.
//!
//! Available with the default-on `field-mode` feature.
//!
//! Pipeline: pairwise ranges (metres) → [`classical_mds`] initial guess →
//! [`robust_layout_refine`] (heights from [`barometric_height`]) →
//! [`gps_anchor_fit`] places the rigid layout on the map from noisy GNSS
//! fixes (resolving the mirror-image ambiguity, with a chirality confidence) →
//! [`anchor_filter`] smooths east/north/rotation and holds still while the
//! group is not moving; [`filtered_map_anchor`] adds per-phone jump holding
//! and frame changes for the mesh. Inputs are distances, not waveforms, so
//! ranges from chirps, claps or any other source work the same. Output
//! positions are metres in a local east/north/up frame.

pub mod anchor_filter;
pub mod barometric_height;
pub mod classical_mds;
pub mod filtered_map_anchor;
pub mod gps_anchor_fit;
pub mod robust_layout_refine;
