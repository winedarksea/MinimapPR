//! Allen–Berkley image enumeration. Along each axis an image is indexed by
//! (n, p) with n ∈ ℤ, p ∈ {0, 1}: room-local coordinate (1 − 2p)·x_s + 2nL.
//! It has hit the min wall |n − p| times and the max wall |n| times; its
//! reflection order is the sum of hits over all three axes.

use super::{ShoeboxRoom, WALL_COUNT};
use crate::physics::geometry::Vec3;

/// One image of the source. Position-independent: `axis_sign` and
/// `translation_m` map any source position to its image, so a moving source
/// keeps the same image set and only the image positions move.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageSource {
    /// +1 or −1 per axis: whether the image is mirrored along that axis.
    pub axis_sign: Vec3,
    /// Room-local translation 2nL per axis.
    pub translation_m: Vec3,
    /// Reflections off each wall, in wall order.
    pub wall_hit_counts: [u32; WALL_COUNT],
    pub reflection_order: u32,
    /// Product of wall pressure reflection coefficients β_i^hits (1 for the direct path).
    pub reflection_gain: f64,
}

impl ImageSource {
    /// World-frame image position for a source at `source_m` in `room`.
    #[inline]
    pub fn position_for(&self, room: &ShoeboxRoom, source_m: Vec3) -> Vec3 {
        std::array::from_fn(|axis| {
            let local = source_m[axis] - room.origin_m[axis];
            room.origin_m[axis] + self.axis_sign[axis] * local + self.translation_m[axis]
        })
    }

    pub fn is_direct_path(&self) -> bool {
        self.reflection_order == 0
    }
}

/// One axis term of an image index.
#[derive(Clone, Copy, Debug)]
struct AxisImageTerm {
    sign: f64,
    translation_m: f64,
    min_wall_hits: u32,
    max_wall_hits: u32,
}

impl AxisImageTerm {
    fn order(&self) -> u32 {
        self.min_wall_hits + self.max_wall_hits
    }
}

/// Every (n, p) term of one axis with at most `max_order` reflections.
fn axis_terms(length_m: f64, max_order: u32) -> Vec<AxisImageTerm> {
    let bound = max_order as i64 + 1;
    let mut terms = Vec::new();
    for n in -bound..=bound {
        for p in 0..=1i64 {
            let term = AxisImageTerm {
                sign: if p == 0 { 1.0 } else { -1.0 },
                translation_m: 2.0 * n as f64 * length_m,
                min_wall_hits: (n - p).unsigned_abs() as u32,
                max_wall_hits: n.unsigned_abs() as u32,
            };
            if term.order() <= max_order {
                terms.push(term);
            }
        }
    }
    terms.sort_by_key(AxisImageTerm::order);
    terms
}

/// All images with reflection order ≤ `max_reflection_order` (order 0 =
/// direct path), sorted by order. Count grows ~ (4/3)·N³.
pub fn enumerate_image_sources(room: &ShoeboxRoom, max_reflection_order: u32) -> Vec<ImageSource> {
    enumerate_image_sources_in_order_range(room, 0, max_reflection_order)
}

/// Images with `minimum_order ≤ order ≤ maximum_order`, sorted by order.
pub fn enumerate_image_sources_in_order_range(
    room: &ShoeboxRoom,
    minimum_order: u32,
    maximum_order: u32,
) -> Vec<ImageSource> {
    let beta = room.wall_pressure_reflection_coefficients();
    let per_axis: Vec<Vec<AxisImageTerm>> = room
        .dimensions_m
        .iter()
        .map(|&length| axis_terms(length, maximum_order))
        .collect();
    let mut images = Vec::new();
    for x in &per_axis[0] {
        for y in per_axis[1]
            .iter()
            .take_while(|y| x.order() + y.order() <= maximum_order)
        {
            for z in per_axis[2]
                .iter()
                .take_while(|z| x.order() + y.order() + z.order() <= maximum_order)
            {
                let order = x.order() + y.order() + z.order();
                if order < minimum_order {
                    continue;
                }
                let wall_hit_counts = [
                    x.min_wall_hits,
                    x.max_wall_hits,
                    y.min_wall_hits,
                    y.max_wall_hits,
                    z.min_wall_hits,
                    z.max_wall_hits,
                ];
                let reflection_gain = wall_hit_counts
                    .iter()
                    .zip(beta)
                    .map(|(&hits, wall_beta)| wall_beta.powi(hits as i32))
                    .product();
                images.push(ImageSource {
                    axis_sign: [x.sign, y.sign, z.sign],
                    translation_m: [x.translation_m, y.translation_m, z.translation_m],
                    wall_hit_counts,
                    reflection_order: order,
                    reflection_gain,
                });
            }
        }
    }
    images.sort_by_key(|image| image.reflection_order);
    images
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::geometry::distance;

    fn test_room() -> ShoeboxRoom {
        ShoeboxRoom::new(
            [1.0, -2.0, 0.0],
            [5.0, 4.0, 3.0],
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        )
        .unwrap()
    }

    #[test]
    fn first_order_images_are_mirrors_in_each_wall() {
        let room = test_room();
        let source = [2.0, -1.0, 1.0];
        let images = enumerate_image_sources(&room, 1);
        assert_eq!(images.len(), 7);
        assert!(images[0].is_direct_path());
        assert_eq!(images[0].position_for(&room, source), source);
        let expected = [
            ([0.0, -1.0, 1.0], 0),  // x = 1 wall
            ([10.0, -1.0, 1.0], 1), // x = 6 wall
            ([2.0, -3.0, 1.0], 2),
            ([2.0, 5.0, 1.0], 3),
            ([2.0, -1.0, -1.0], 4),
            ([2.0, -1.0, 5.0], 5),
        ];
        let beta = room.wall_pressure_reflection_coefficients();
        for (position, wall) in expected {
            let image = images[1..]
                .iter()
                .find(|image| distance(image.position_for(&room, source), position) < 1e-12)
                .unwrap_or_else(|| panic!("missing mirror {position:?}"));
            assert_eq!(image.wall_hit_counts.iter().sum::<u32>(), 1);
            assert_eq!(image.wall_hit_counts[wall], 1);
            assert!((image.reflection_gain - beta[wall]).abs() < 1e-15);
        }
    }

    #[test]
    fn image_counts_match_closed_form_and_ranges_partition() {
        let room = test_room();
        // Lattice points with Σ|axis order| ≤ N where each axis order k ≥ 1
        // has 2 (n, p) terms and k = 0 has 1: count = Σ_k shell(k).
        for max_order in [0u32, 1, 2, 5, 9] {
            let all = enumerate_image_sources(&room, max_order);
            let expected: usize = (0..=max_order as usize)
                .map(|k| if k == 0 { 1 } else { 4 * k * k + 2 })
                .sum();
            assert_eq!(all.len(), expected, "order {max_order}");
            let low = enumerate_image_sources_in_order_range(&room, 0, max_order / 2);
            let high = enumerate_image_sources_in_order_range(&room, max_order / 2 + 1, max_order);
            assert_eq!(low.len() + high.len(), all.len());
        }
    }
}
