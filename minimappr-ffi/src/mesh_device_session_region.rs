//! The session region on a device: the host turns its own fix and week into
//! the coarse region (`field_classification::session_region`) and publishes
//! it in kind 36 `SessionSettings`; every phone reads it back through
//! `FieldSessionSettings.session_region` and evaluates the geomodel there.
//! A region change is an ordinary later epoch, so a joiner (or a successor
//! host) mirrors it like any setting, without rebuilding its chirp runtime.

use minimappr_core::field_classification::{next_session_region, SessionRegionConfig, SessionRegionFix};
use minimappr_core::mesh::regionally_uncertain_labels::RegionallyUncertainLabels;
use minimappr_core::protocol::session_settings_messages::{SessionRegion, SessionSettings};

use crate::error::FieldFfiError;
use crate::mesh_device::FieldMeshDevice;
use crate::sync_status::FieldDeviceRole;

/// A place and BirdNET week (1..=48). Into `publish_session_region` it is
/// the host's own fix; out of the session settings it is the coarse region.
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FieldSessionRegion {
    pub latitude_degrees: f64,
    pub longitude_degrees: f64,
    pub birdnet_week: u8,
}

impl From<&SessionRegion> for FieldSessionRegion {
    fn from(region: &SessionRegion) -> Self {
        Self {
            latitude_degrees: f64::from(region.latitude_degrees),
            longitude_degrees: f64::from(region.longitude_degrees),
            birdnet_week: region.birdnet_week,
        }
    }
}

/// Back to the logged value, bit for bit, for a region that came from it.
impl From<FieldSessionRegion> for SessionRegion {
    fn from(region: FieldSessionRegion) -> Self {
        Self {
            latitude_degrees: region.latitude_degrees as f32,
            longitude_degrees: region.longitude_degrees as f32,
            birdnet_week: region.birdnet_week,
        }
    }
}

#[uniffi::export]
impl FieldMeshDevice {
    /// Host only: share the coarse region for `host_fix` (None withdraws it:
    /// no fix, or unusual-species flagging switched off). Publishes a later
    /// epoch only when the region actually moves (a cell edge plus margin,
    /// or a new week), so calling on every fix is cheap. Returns the region
    /// the session now carries.
    pub fn publish_session_region(&self, host_fix: Option<FieldSessionRegion>) -> Result<Option<FieldSessionRegion>, FieldFfiError> {
        let mut state = self.lock();
        if state.role != FieldDeviceRole::Host || state.host.is_none() {
            return Err(FieldFfiError::InvalidArgument { detail: "only the hosting phone publishes the session region".into() });
        }
        let adopted = state
            .session_settings
            .adopted
            .clone()
            .ok_or_else(|| FieldFfiError::InvalidArgument { detail: "the host has no session settings".into() })?;
        let fix = host_fix.map(|fix| SessionRegionFix {
            latitude_degrees: fix.latitude_degrees,
            longitude_degrees: fix.longitude_degrees,
            birdnet_week: fix.birdnet_week,
        });
        let region = next_session_region(adopted.region.as_ref(), fix.as_ref(), &SessionRegionConfig::default())
            .map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
        if region == adopted.region {
            return Ok(region.as_ref().map(FieldSessionRegion::from));
        }
        let host = state.host.as_mut().expect("checked above");
        let published = host
            .publish_session_settings(SessionSettings { region, ..adopted })
            .map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
        // Same chirp and trigger: the running chirp runtime stays as it is.
        state.session_settings.adopted = Some(published);
        Ok(region.as_ref().map(FieldSessionRegion::from))
    }

    /// Every phone: the session label ids the range model calls unlikely in
    /// `session_region`, the one of the session settings the model ran for
    /// (empty withdraws them). A detection led by one
    /// of them below `unusual_species_report_score` is uncertain: the host
    /// lists it as a call of its own that changes no other call, clip, chirp
    /// round or bird, and each phone's picture counts it apart. This phone
    /// also marks its reports of these species, for phones without the model;
    /// a mark counts only while the session is still in that region.
    pub fn set_regionally_unlikely_labels(&self, label_ids: Vec<u32>, unusual_species_report_score: f32, session_region: Option<FieldSessionRegion>) {
        let labels = RegionallyUncertainLabels::new(label_ids, unusual_species_report_score, session_region.map(SessionRegion::from));
        let mut state = self.lock();
        if let Some(host) = state.host.as_mut() {
            host.calls.regionally_uncertain_labels = host.calls.regionally_uncertain_labels.with_own_labels_of(labels.clone());
        }
        state.picture.set_regionally_uncertain_labels(labels);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_device::FieldDeviceSetup;
    use crate::mesh_tuning::default_field_mesh_tuning;
    use crate::reportable_sound_category_ffi::FieldReportableSoundCategory;

    const SECOND_NS: i64 = 1_000_000_000;

    fn device(role: FieldDeviceRole) -> FieldMeshDevice {
        let setup = FieldDeviceSetup {
            node_id: 7,
            session_id: vec![0x5A; 16],
            role,
            platform_name: "synthetic".into(),
            app_version: "test".into(),
            can_classify: false,
            can_emit_chirps: true,
            reportable_sound_categories: vec![FieldReportableSoundCategory::Birds],
            rolling_buffer_seconds: 20,
            display_name: None,
            transport: None,
            available_classifier_model_ids: vec![3],
        };
        FieldMeshDevice::new(setup, default_field_mesh_tuning(), SECOND_NS, None).expect("device")
    }

    fn fix(latitude_degrees: f64, longitude_degrees: f64, birdnet_week: u8) -> Option<FieldSessionRegion> {
        Some(FieldSessionRegion { latitude_degrees, longitude_degrees, birdnet_week })
    }

    fn epoch(device: &FieldMeshDevice) -> u32 {
        device.session_settings().expect("host settings").settings_epoch
    }

    #[test]
    fn the_host_publishes_a_rounded_region_once_per_move() {
        let host = device(FieldDeviceRole::Host);
        assert_eq!(host.publish_session_region(None).unwrap(), None, "nothing to withdraw");
        assert_eq!(epoch(&host), 1);
        let region = host.publish_session_region(fix(44.987, -93.258, 45)).unwrap().expect("region");
        assert!((region.latitude_degrees - 45.0).abs() < 1e-4 && (region.longitude_degrees + 93.3).abs() < 1e-4);
        assert_eq!(epoch(&host), 2);
        assert_eq!(host.session_settings().unwrap().session_region, Some(region));
        host.publish_session_region(fix(44.99, -93.25, 45)).unwrap();
        assert_eq!(epoch(&host), 2, "a fix inside the cell publishes nothing");
        host.publish_session_region(fix(44.99, -93.25, 46)).unwrap();
        assert_eq!(epoch(&host), 3, "a new week moves the region");
        assert_eq!(host.publish_session_region(None).unwrap(), None);
        assert_eq!(host.session_settings().unwrap().session_region, None);
    }

    #[test]
    fn a_settings_edit_keeps_the_region_and_joiners_cannot_publish() {
        let host = device(FieldDeviceRole::Host);
        host.publish_session_region(fix(44.987, -93.258, 45)).unwrap();
        let edited = host.update_session_settings(default_field_mesh_tuning(), vec![FieldReportableSoundCategory::Birds], crate::classifier_chain_ffi::default_session_classifier_members()).expect("edit");
        assert!(edited.session_region.is_some());
        assert!(host.publish_session_region(fix(91.0, 0.0, 45)).is_err(), "not a coordinate");
        let joiner = device(FieldDeviceRole::Joiner);
        assert!(joiner.publish_session_region(fix(44.987, -93.258, 45)).is_err());
    }
}
