//! The coarse session region a host publishes in `SessionSettings`: its fix
//! snapped to a grid plus the BirdNET week. Every phone evaluates the
//! geomodel for this one region, so a call heard by several phones is
//! filtered against one species list (a joiner without a fix gets it too).

use std::fmt;

use crate::protocol::session_settings_messages::SessionRegion;

use super::config::SessionRegionConfig;

/// Weeks in the BirdNET geomodel year (four per month).
pub const BIRDNET_WEEKS_PER_YEAR: u8 = 48;
const MAXIMUM_LATITUDE_DEGREES: f64 = 90.0;
const MAXIMUM_LONGITUDE_DEGREES: f64 = 180.0;
const FULL_TURN_DEGREES: f64 = 360.0;

/// The host's own fix and the current week, before rounding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SessionRegionFix {
    pub latitude_degrees: f64,
    pub longitude_degrees: f64,
    pub birdnet_week: u8,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SessionRegionError {
    CoordinateOutOfRange { latitude_degrees: f64, longitude_degrees: f64 },
    WeekOutOfRange { birdnet_week: u8 },
}

impl fmt::Display for SessionRegionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoordinateOutOfRange { latitude_degrees, longitude_degrees } => {
                write!(formatter, "session region {latitude_degrees}, {longitude_degrees} is not a coordinate")
            }
            Self::WeekOutOfRange { birdnet_week } => write!(formatter, "BirdNET week {birdnet_week} is outside 1..={BIRDNET_WEEKS_PER_YEAR}"),
        }
    }
}

impl std::error::Error for SessionRegionError {}

fn validate(fix: &SessionRegionFix) -> Result<(), SessionRegionError> {
    let latitude_valid = fix.latitude_degrees.is_finite() && fix.latitude_degrees.abs() <= MAXIMUM_LATITUDE_DEGREES;
    let longitude_valid = fix.longitude_degrees.is_finite() && fix.longitude_degrees.abs() <= MAXIMUM_LONGITUDE_DEGREES;
    if !(latitude_valid && longitude_valid) {
        return Err(SessionRegionError::CoordinateOutOfRange { latitude_degrees: fix.latitude_degrees, longitude_degrees: fix.longitude_degrees });
    }
    if !(1..=BIRDNET_WEEKS_PER_YEAR).contains(&fix.birdnet_week) {
        return Err(SessionRegionError::WeekOutOfRange { birdnet_week: fix.birdnet_week });
    }
    Ok(())
}

fn snap(degrees: f64, step_degrees: f64) -> f32 {
    ((degrees / step_degrees).round() * step_degrees) as f32
}

/// One spelling per meridian: +180 and -180 are the same place, and the
/// geomodel takes raw longitude, so both must publish as -180.
fn canonical_longitude_degrees(longitude_degrees: f32) -> f32 {
    if longitude_degrees >= 180.0 { longitude_degrees - 360.0 } else { longitude_degrees }
}

/// `fix` snapped to the config's grid.
pub fn rounded_session_region(fix: &SessionRegionFix, config: &SessionRegionConfig) -> Result<SessionRegion, SessionRegionError> {
    validate(fix)?;
    Ok(SessionRegion {
        latitude_degrees: snap(fix.latitude_degrees, config.rounding_degrees),
        longitude_degrees: canonical_longitude_degrees(snap(fix.longitude_degrees, config.rounding_degrees)),
        birdnet_week: fix.birdnet_week,
    })
}

/// Shortest signed longitude difference (across the antimeridian too).
fn longitude_difference_degrees(from: f64, to: f64) -> f64 {
    let difference = (to - from).rem_euclid(FULL_TURN_DEGREES);
    if difference > MAXIMUM_LONGITUDE_DEGREES { difference - FULL_TURN_DEGREES } else { difference }
}

/// The region the session should carry after the host reports `fix`
/// (None: no fix, or the host stopped flagging unusual species). The
/// current region is kept while the week is unchanged and the fix stays
/// within its cell plus the hysteresis margin, so a fix wandering on a cell
/// edge does not republish the settings.
pub fn next_session_region(
    current: Option<&SessionRegion>,
    fix: Option<&SessionRegionFix>,
    config: &SessionRegionConfig,
) -> Result<Option<SessionRegion>, SessionRegionError> {
    let Some(fix) = fix else { return Ok(None) };
    validate(fix)?;
    if let Some(current) = current.filter(|current| current.birdnet_week == fix.birdnet_week) {
        let keep_within_degrees = config.rounding_degrees / 2.0 + config.change_hysteresis_degrees;
        let latitude_offset = (fix.latitude_degrees - f64::from(current.latitude_degrees)).abs();
        let longitude_offset = longitude_difference_degrees(f64::from(current.longitude_degrees), fix.longitude_degrees).abs();
        if latitude_offset <= keep_within_degrees && longitude_offset <= keep_within_degrees {
            return Ok(Some(*current));
        }
    }
    rounded_session_region(fix, config).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fix(latitude_degrees: f64, longitude_degrees: f64, birdnet_week: u8) -> SessionRegionFix {
        SessionRegionFix { latitude_degrees, longitude_degrees, birdnet_week }
    }

    #[test]
    fn a_fix_snaps_to_the_grid_and_keeps_its_week() {
        let region = rounded_session_region(&fix(44.987, -93.258, 45), &SessionRegionConfig::default()).unwrap();
        assert_eq!(region, SessionRegion { latitude_degrees: 45.0, longitude_degrees: -93.3, birdnet_week: 45 });
    }

    #[test]
    fn invalid_fixes_and_weeks_are_refused() {
        let config = SessionRegionConfig::default();
        assert!(rounded_session_region(&fix(91.0, 0.0, 1), &config).is_err());
        assert!(rounded_session_region(&fix(f64::NAN, 0.0, 1), &config).is_err());
        assert!(rounded_session_region(&fix(0.0, 0.0, 0), &config).is_err());
        assert!(rounded_session_region(&fix(0.0, 0.0, BIRDNET_WEEKS_PER_YEAR + 1), &config).is_err());
    }

    #[test]
    fn a_fix_wandering_over_a_cell_edge_keeps_the_region() {
        let config = SessionRegionConfig::default();
        let current = next_session_region(None, Some(&fix(44.96, -93.26, 45)), &config).unwrap().unwrap();
        assert_eq!(current.latitude_degrees, 45.0);
        // 44.94 rounds to 44.9, but it is only 0.06 degrees from the centre.
        let wandered = next_session_region(Some(&current), Some(&fix(44.94, -93.26, 45)), &config).unwrap();
        assert_eq!(wandered, Some(current));
        let moved = next_session_region(Some(&current), Some(&fix(44.92, -93.26, 45)), &config).unwrap().unwrap();
        assert!((moved.latitude_degrees - 44.9).abs() < 1e-4);
    }

    #[test]
    fn a_new_week_or_no_fix_replaces_the_region() {
        let config = SessionRegionConfig::default();
        let current = rounded_session_region(&fix(44.96, -93.26, 45), &config).unwrap();
        let next_week = next_session_region(Some(&current), Some(&fix(44.96, -93.26, 46)), &config).unwrap().unwrap();
        assert_eq!(next_week.birdnet_week, 46);
        assert_eq!(next_session_region(Some(&current), None, &config).unwrap(), None);
    }

    #[test]
    fn the_antimeridian_is_one_cell_edge_not_a_world_away() {
        let config = SessionRegionConfig::default();
        let current = rounded_session_region(&fix(-17.0, 179.98, 10), &config).unwrap();
        assert_eq!(current.longitude_degrees, -180.0, "+180 publishes as -180");
        let across = next_session_region(Some(&current), Some(&fix(-17.0, -179.99, 10)), &config).unwrap();
        assert_eq!(across, Some(current));
        let west_of_line = rounded_session_region(&fix(-17.0, -179.99, 10), &config).unwrap();
        assert_eq!(west_of_line, current, "one place, one region");
    }
}
