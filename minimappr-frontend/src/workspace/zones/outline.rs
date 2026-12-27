//! The outline of a zone: whether it can be saved, and starter shapes.
//!
//! Points are `[lat, lon]` in degrees, in drawing order, without a repeated last
//! point; the server stores `[lat, lon]` too.

pub type OutlinePoint = [f64; 2];

pub const MIN_OUTLINE_POINTS: usize = 3;
/// Below this the points lie on one line. Far smaller than any zone, also indoors.
const MIN_OUTLINE_AREA_M2: f64 = 0.01;
const EARTH_RADIUS_M: f64 = 6_371_000.0;
/// Keeps the metres per degree of longitude above zero at the poles.
const MIN_LONGITUDE_SCALE: f64 = 0.01;

/// The points of a stored polygon, which may repeat its first one at the end.
fn open_ring(polygon_geo: &[Vec<f64>]) -> Vec<&[f64]> {
    let mut ring: Vec<&[f64]> = polygon_geo.iter().map(Vec::as_slice).filter(|point| point.len() >= 2).collect();
    if ring.len() > 1 && ring[0][..2] == ring[ring.len() - 1][..2] {
        ring.pop();
    }
    ring
}

pub fn open_outline(polygon_geo: &[Vec<f64>]) -> Vec<OutlinePoint> {
    open_ring(polygon_geo).into_iter().map(|point| [point[0], point[1]]).collect()
}

/// What is stored after latitude and longitude, an altitude, for each point of `open_outline`.
pub fn values_after_position(polygon_geo: &[Vec<f64>]) -> Vec<Vec<f64>> {
    open_ring(polygon_geo).into_iter().map(|point| point[2..].to_vec()).collect()
}

/// The middle of the points; `None` without any.
pub fn outline_center(points: &[OutlinePoint]) -> Option<OutlinePoint> {
    let count = points.len() as f64;
    let mean = |axis: usize| points.iter().map(|point| point[axis]).sum::<f64>() / count;
    (!points.is_empty()).then(|| [mean(0), mean(1)])
}

fn longitude_scale(lat: f64) -> f64 {
    lat.to_radians().cos().abs().max(MIN_LONGITUDE_SCALE)
}

pub fn square_around(center: OutlinePoint, half_width_m: f64) -> Vec<OutlinePoint> {
    let [lat, lon] = center;
    let delta_lat = (half_width_m / EARTH_RADIUS_M).to_degrees();
    let delta_lon = (half_width_m / (EARTH_RADIUS_M * longitude_scale(lat))).to_degrees();
    vec![
        [lat - delta_lat, lon - delta_lon],
        [lat - delta_lat, lon + delta_lon],
        [lat + delta_lat, lon + delta_lon],
        [lat + delta_lat, lon - delta_lon],
    ]
}

/// East and north of the first point, in metres: small numbers, so nothing is lost to rounding.
fn local_metres(points: &[OutlinePoint]) -> Vec<(f64, f64)> {
    let [first_lat, first_lon] = points[0];
    let east_radius_m = EARTH_RADIUS_M * longitude_scale(first_lat);
    let metres = |[lat, lon]: &OutlinePoint| {
        ((lon - first_lon).to_radians() * east_radius_m, (lat - first_lat).to_radians() * EARTH_RADIUS_M)
    };
    points.iter().map(metres).collect()
}

/// Positive when `c` is left of the line from `a` to `b`, zero when it is on it.
fn turn(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn is_in_box(a: (f64, f64), b: (f64, f64), point: (f64, f64)) -> bool {
    point.0 >= a.0.min(b.0) && point.0 <= a.0.max(b.0) && point.1 >= a.1.min(b.1) && point.1 <= a.1.max(b.1)
}

/// Touching counts: such an outline has no clear inside either.
fn sides_meet(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let (c_turn, d_turn, a_turn, b_turn) = (turn(a, b, c), turn(a, b, d), turn(c, d, a), turn(c, d, b));
    (c_turn * d_turn < 0.0 && a_turn * b_turn < 0.0)
        || (c_turn == 0.0 && is_in_box(a, b, c))
        || (d_turn == 0.0 && is_in_box(a, b, d))
        || (a_turn == 0.0 && is_in_box(c, d, a))
        || (b_turn == 0.0 && is_in_box(c, d, b))
}

/// The side after `shared` runs back over the one before it.
fn runs_back(before: (f64, f64), shared: (f64, f64), after: (f64, f64)) -> bool {
    let same_way =
        (before.0 - shared.0) * (after.0 - shared.0) + (before.1 - shared.1) * (after.1 - shared.1) > 0.0;
    turn(before, shared, after) == 0.0 && same_way
}

fn crosses_itself(points: &[(f64, f64)]) -> bool {
    let count = points.len();
    let at = |index: usize| points[index % count];
    let has_spike = (0..count).any(|index| runs_back(at(index), at(index + 1), at(index + 2)));
    let has_crossing = (0..count).any(|first| {
        // Neighbouring sides share a point, which is no crossing.
        (first + 2..count)
            .filter(|second| (second + 1) % count != first)
            .any(|second| sides_meet(at(first), at(first + 1), at(second), at(second + 1)))
    });
    has_spike || has_crossing
}

fn area_m2(points: &[(f64, f64)]) -> f64 {
    let doubled: f64 = (0..points.len())
        .map(|index| {
            let (a, b) = (points[index], points[(index + 1) % points.len()]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum();
    doubled.abs() / 2.0
}

/// Why this outline cannot be saved, with what to do about it.
pub fn outline_problem(points: &[OutlinePoint]) -> Option<String> {
    if points.len() < MIN_OUTLINE_POINTS {
        let missing = MIN_OUTLINE_POINTS - points.len();
        let noun = if missing == 1 { "point" } else { "points" };
        return Some(format!("A zone needs at least {MIN_OUTLINE_POINTS} points: add {missing} more {noun}."));
    }
    if points.iter().any(|[lat, lon]| !(-90.0..=90.0).contains(lat) || !(-180.0..=180.0).contains(lon)) {
        return Some("A point is outside the map. Move or remove it.".to_string());
    }
    if (0..points.len()).any(|index| points[index] == points[(index + 1) % points.len()]) {
        return Some("Two neighbouring points are at the same place. Move or remove one.".to_string());
    }
    let metres = local_metres(points);
    // Before the area: a figure of eight can have none either, and needs another repair.
    if points.len() > MIN_OUTLINE_POINTS && crosses_itself(&metres) {
        return Some("The outline crosses itself. Move or remove a point.".to_string());
    }
    (area_m2(&metres) < MIN_OUTLINE_AREA_M2).then(|| "The points lie on one line. Move one to the side.".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [OutlinePoint; 4] = [[40.0, -88.0], [40.0, -87.999], [40.001, -87.999], [40.001, -88.0]];

    #[test]
    fn a_plain_outline_can_be_saved_in_either_direction() {
        assert_eq!(outline_problem(&SQUARE), None);
        let mut reversed = SQUARE;
        reversed.reverse();
        assert_eq!(outline_problem(&reversed), None);
        let dented = [SQUARE[0], [40.0008, -87.9995], SQUARE[1], SQUARE[2], SQUARE[3]];
        assert_eq!(outline_problem(&dented), None);
        let with_a_point_on_a_side = [SQUARE[0], [40.0, -87.9995], SQUARE[1], SQUARE[2], SQUARE[3]];
        assert_eq!(outline_problem(&with_a_point_on_a_side), None);
        assert_eq!(outline_problem(&square_around([-33.9, 151.2], 1.0)), None, "a small indoor zone");
    }

    #[test]
    fn too_few_points_say_how_many_are_missing() {
        assert!(outline_problem(&[]).unwrap().contains("add 3 more points"));
        assert!(outline_problem(&SQUARE[..2]).unwrap().contains("add 1 more point."));
    }

    #[test]
    fn a_crossing_outline_is_refused_wherever_it_starts() {
        let mut bow_tie = [SQUARE[0], SQUARE[2], SQUARE[1], SQUARE[3]];
        for _ in 0..4 {
            assert!(outline_problem(&bow_tie).unwrap().contains("crosses itself"), "{bow_tie:?}");
            bow_tie.rotate_left(1);
        }
        let touches_another_side = [SQUARE[0], SQUARE[1], SQUARE[2], [40.0, -87.9995], SQUARE[3]];
        assert!(outline_problem(&touches_another_side).unwrap().contains("crosses itself"));
        let mut has_a_spike = [SQUARE[0], [40.0, -87.998], SQUARE[1], SQUARE[2], SQUARE[3]];
        for _ in 0..5 {
            assert!(outline_problem(&has_a_spike).unwrap().contains("crosses itself"), "{has_a_spike:?}");
            has_a_spike.rotate_left(1);
        }
    }

    #[test]
    fn points_without_an_area_are_refused() {
        assert!(outline_problem(&[[40.0, -88.0], [40.001, -88.0], [40.002, -88.0]]).unwrap().contains("one line"));
        assert!(outline_problem(&[SQUARE[0], SQUARE[1], SQUARE[1]]).unwrap().contains("same place"));
        assert!(outline_problem(&[SQUARE[0], SQUARE[1], [f64::NAN, -88.0]]).unwrap().contains("outside"));
    }

    #[test]
    fn a_stored_outline_is_kept_exactly() {
        let mut closed: Vec<Vec<f64>> = SQUARE.iter().map(|point| point.to_vec()).collect();
        assert_eq!(open_outline(&closed), SQUARE);
        closed.push(closed[0].clone());
        assert_eq!(open_outline(&closed), SQUARE);
        closed[1].push(210.5);
        assert_eq!(open_outline(&closed), SQUARE);
        assert_eq!(values_after_position(&closed), [vec![], vec![210.5], vec![], vec![]]);
        assert_eq!(outline_center(&[]), None);
    }

    #[test]
    fn a_square_has_the_asked_half_width() {
        let metres = local_metres(&square_around([45.0, -93.0], 25.0));
        assert!((metres[1].0 - 50.0).abs() < 0.01 && (metres[2].1 - 50.0).abs() < 0.01, "{metres:?}");
    }
}
