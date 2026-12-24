//! Shape checks a site-geometry push must pass before it replaces the solve
//! geometry (split from `dsp_geometry_config.rs` to keep it focused).

use minimappr_core::localization_sensor_entry::SiteGeometryPush;
use minimappr_core::node_temperature_override::is_valid_node_temperature_override_c;

use super::{array_overrides, is_valid_geodetic_point, SiteGeometryError};

/// A quaternion this short has no defined rotation axis.
const MINIMUM_QUATERNION_NORM: f64 = 1e-9;

/// Shape checks a push must pass before it can replace the solve geometry.
pub fn validate_site_geometry_push(push: &SiteGeometryPush) -> Result<(), SiteGeometryError> {
    if push.site_frame_id.trim().is_empty() {
        return Err(SiteGeometryError::EmptySiteFrameId);
    }
    let origin = push.site_origin;
    if !is_valid_geodetic_point(origin.lat, origin.lon, origin.alt_m) {
        return Err(SiteGeometryError::InvalidSiteOrigin {
            detail: format!(
                "lat/lon must be finite within [-90, 90]/[-180, 180] and alt_m finite (got {}, {}, {})",
                origin.lat, origin.lon, origin.alt_m
            ),
        });
    }
    for (node_id, temperature_c) in &push.node_temperature_overrides_c {
        if !is_valid_node_temperature_override_c(*temperature_c) {
            return Err(SiteGeometryError::InvalidNodeTemperatureOverride {
                node_id: node_id.clone(),
                temperature_c: *temperature_c,
            });
        }
    }
    for (node_id, placement) in &push.node_placements {
        let invalid = |detail: String| SiteGeometryError::InvalidNodePlacement {
            node_id: node_id.clone(),
            detail,
        };
        if node_id.trim().is_empty() {
            return Err(invalid("node_id must not be empty".to_string()));
        }
        match placement.position_m {
            Some(position_m) if !position_m.iter().all(|axis| axis.is_finite()) => {
                return Err(invalid(format!(
                    "position_m must be finite (got {position_m:?})"
                )));
            }
            None if placement.position_std_m.is_some() => {
                return Err(invalid(
                    "position_std_m without position_m has nothing to describe".to_string(),
                ));
            }
            None if placement.pinned_body_to_world_quaternion_wxyz().is_none()
                && !array_overrides::has_array_overrides(placement) =>
            {
                return Err(invalid(
                    "a placement needs position_m, body_to_world_quaternion_wxyz, \
                     operator_orientation_override, \
                     sensor_offsets_m, sensor_polarity or mount_height"
                        .to_string(),
                ));
            }
            _ => {}
        }
        if let Some(position_std_m) = placement.position_std_m {
            if !position_std_m.is_finite() || position_std_m < 0.0 {
                return Err(invalid(format!(
                    "position_std_m must be finite and >= 0 (got {position_std_m})"
                )));
            }
        }
        array_overrides::validate_array_overrides(placement).map_err(invalid)?;
        if let Some(quaternion) = placement.body_to_world_quaternion_wxyz {
            let norm = quaternion.iter().map(|c| c * c).sum::<f64>().sqrt();
            if !norm.is_finite() || norm < MINIMUM_QUATERNION_NORM {
                return Err(invalid(format!(
                    "body_to_world_quaternion_wxyz must be finite and non-zero (got {quaternion:?})"
                )));
            }
        }
    }
    Ok(())
}
