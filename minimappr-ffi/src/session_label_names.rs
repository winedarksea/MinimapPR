//! Label names logged by the host (FFI surface 8, kind 37): a phone names a
//! label only when it has that model's label file, so the host logs the
//! name and group of each label the first time it appears in a call, and
//! every phone's picture carries them (`FieldSessionPicture.label_names`).
//! The host's shell names labels from its own files; a label the host
//! cannot name stays a number everywhere it lacks the file.

use minimappr_core::classifier_chain::decode_session_label_id;
use minimappr_core::protocol::detection_messages::SessionLabelName;

use crate::error::FieldFfiError;
use crate::mesh_device::FieldMeshDevice;
use crate::sync_status::FieldDeviceRole;

/// One label's display name, as the host logged it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FieldSessionLabelName {
    /// Session label id (`session_label_id(model, row)`).
    pub label_id: u32,
    pub common_name: String,
    /// BirdNET's scientific name; the raw label for the other models.
    pub scientific_name: String,
    /// BirdNET V3 `taxon_group`, or the model's own group for the others.
    pub group: String,
}

impl From<&SessionLabelName> for FieldSessionLabelName {
    fn from(name: &SessionLabelName) -> Self {
        Self {
            label_id: name.label_id,
            common_name: name.common_name.clone(),
            scientific_name: name.scientific_name.clone(),
            group: name.group.clone(),
        }
    }
}

fn wire_label_name(name: FieldSessionLabelName) -> Result<SessionLabelName, FieldFfiError> {
    decode_session_label_id(name.label_id).map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
    if name.common_name.trim().is_empty() {
        return Err(FieldFfiError::InvalidArgument { detail: format!("label {} has a blank name", name.label_id) });
    }
    Ok(SessionLabelName { label_id: name.label_id, common_name: name.common_name, scientific_name: name.scientific_name, group: name.group })
}

#[uniffi::export]
impl FieldMeshDevice {
    /// Host only: logs each name whose label id the session has not named
    /// yet (the first name wins). Returns how many were newly logged; they
    /// reach every phone with the next log broadcast. Every name is checked
    /// before any is logged.
    pub fn log_session_label_names(&self, names: Vec<FieldSessionLabelName>) -> Result<u32, FieldFfiError> {
        let wire_names = names.into_iter().map(wire_label_name).collect::<Result<Vec<_>, _>>()?;
        let mut state = self.lock();
        if state.role != FieldDeviceRole::Host {
            return Err(FieldFfiError::InvalidArgument { detail: "only the hosting phone logs label names".into() });
        }
        let host = state.host.as_mut().ok_or_else(|| FieldFfiError::InvalidArgument { detail: "the host has no session yet".into() })?;
        let host_term = host.host_term;
        let newly_logged = wire_names.iter().filter(|name| host.event_log.append_label_name_if_new(host_term, name)).count();
        Ok(u32::try_from(newly_logged).expect("a call's label names fit in u32"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_device::FieldDeviceSetup;
    use crate::mesh_tuning::default_field_mesh_tuning;
    use crate::reportable_sound_category_ffi::FieldReportableSoundCategory;
    use minimappr_core::classifier_chain::session_label_id;

    const SECOND_NS: i64 = 1_000_000_000;
    const YAMNET_MODEL_ID: u16 = 4;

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

    fn yamnet_name(row: u32, common_name: &str) -> FieldSessionLabelName {
        FieldSessionLabelName {
            label_id: session_label_id(YAMNET_MODEL_ID, row).expect("yamnet row"),
            common_name: common_name.into(),
            scientific_name: "/m/0k5j".into(),
            group: "AudioSet sound event".into(),
        }
    }

    #[test]
    fn the_host_logs_each_label_once_and_its_picture_names_it() {
        let host = device(FieldDeviceRole::Host);
        assert_eq!(host.log_session_label_names(vec![yamnet_name(111, "Bird")]).unwrap(), 1);
        assert_eq!(host.log_session_label_names(vec![yamnet_name(111, "Birb"), yamnet_name(112, "Owl")]).unwrap(), 1);
        host.tick(2 * SECOND_NS);
        let picture = host.session_picture(2 * SECOND_NS);
        assert_eq!(picture.label_names, vec![yamnet_name(111, "Bird"), yamnet_name(112, "Owl")]);
    }

    #[test]
    fn joiners_and_malformed_names_are_refused() {
        assert!(device(FieldDeviceRole::Joiner).log_session_label_names(vec![yamnet_name(1, "Speech")]).is_err());
        let host = device(FieldDeviceRole::Host);
        assert!(host.log_session_label_names(vec![yamnet_name(1, "Speech"), yamnet_name(2, "  ")]).is_err());
        let unknown_space = FieldSessionLabelName { label_id: u32::MAX, ..yamnet_name(1, "Speech") };
        assert!(host.log_session_label_names(vec![unknown_space]).is_err());
        assert_eq!(host.log_session_label_names(vec![yamnet_name(1, "Speech")]).unwrap(), 1, "a refused batch logs nothing");
    }
}
