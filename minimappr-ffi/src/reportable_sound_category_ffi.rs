//! Reportable sound categories across the FFI (surface 8): what a host's
//! session reports, chosen apart from which models run. The shell derives
//! the models to run from the selection; every phone derives its Stage-1
//! triggers from the session's set (`FieldSessionSettings`).

use minimappr_core::classifier_chain::FieldPhoneClassifierBackend;
use minimappr_core::field_classification::{
    classifier_model_ids_for_categories, stage1_detection_modes_for_categories, ReportableSoundCategory, ReportableSoundCategoryLabelTable,
};
use minimappr_core::stage1::Stage1DetectionMode;

use crate::error::FieldFfiError;
use crate::stage1_detector::FieldStage1Mode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum FieldReportableSoundCategory {
    Birds,
    Drone,
    /// Gunshots, explosions, fireworks and sirens. Experimental: the labels
    /// it reads have not been scored on recordings.
    GunshotExplosion,
}

impl From<FieldReportableSoundCategory> for ReportableSoundCategory {
    fn from(category: FieldReportableSoundCategory) -> Self {
        match category {
            FieldReportableSoundCategory::Birds => Self::Birds,
            FieldReportableSoundCategory::Drone => Self::Drone,
            FieldReportableSoundCategory::GunshotExplosion => Self::GunshotExplosion,
        }
    }
}

impl From<ReportableSoundCategory> for FieldReportableSoundCategory {
    fn from(category: ReportableSoundCategory) -> Self {
        match category {
            ReportableSoundCategory::Birds => Self::Birds,
            ReportableSoundCategory::Drone => Self::Drone,
            ReportableSoundCategory::GunshotExplosion => Self::GunshotExplosion,
        }
    }
}

impl From<Stage1DetectionMode> for FieldStage1Mode {
    fn from(mode: Stage1DetectionMode) -> Self {
        match mode {
            Stage1DetectionMode::Birds => Self::Birds,
            Stage1DetectionMode::LowBand => Self::LowBand,
        }
    }
}

pub(crate) fn core_categories(categories: &[FieldReportableSoundCategory]) -> Vec<ReportableSoundCategory> {
    categories.iter().copied().map(ReportableSoundCategory::from).collect()
}

/// Model ids the categories need, in chain order (3 BirdNET, 4 YAMNet,
/// 5 drone head): what the shell enables in its chain.
#[uniffi::export]
pub fn classifier_model_ids_for_sound_categories(categories: Vec<FieldReportableSoundCategory>) -> Vec<u16> {
    classifier_model_ids_for_categories(&core_categories(&categories))
}

/// The Stage-1 triggers the categories run, Birds first.
#[uniffi::export]
pub fn stage1_modes_for_sound_categories(categories: Vec<FieldReportableSoundCategory>) -> Vec<FieldStage1Mode> {
    stage1_detection_modes_for_categories(&core_categories(&categories)).into_iter().map(FieldStage1Mode::from).collect()
}

/// The category a model's label reports (by name; `birdnet_taxon_group` is
/// the V3 labels CSV `taxon_group`, read for BirdNET only), or None.
#[uniffi::export]
pub fn reportable_sound_category_of_label(
    classifier_model_id: u16,
    label_name: String,
    birdnet_taxon_group: Option<String>,
) -> Result<Option<FieldReportableSoundCategory>, FieldFfiError> {
    let backend = FieldPhoneClassifierBackend::from_classifier_model_id(classifier_model_id)
        .map_err(|error| FieldFfiError::InvalidArgument { detail: error.to_string() })?;
    Ok(ReportableSoundCategoryLabelTable::default()
        .category_of_label(backend, &label_name, birdnet_taxon_group.as_deref())
        .map(FieldReportableSoundCategory::from))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drone_selection_adds_the_low_band_trigger_and_its_models() {
        let birds_and_drone = vec![FieldReportableSoundCategory::Birds, FieldReportableSoundCategory::Drone];
        assert_eq!(stage1_modes_for_sound_categories(birds_and_drone.clone()), vec![FieldStage1Mode::Birds, FieldStage1Mode::LowBand]);
        assert_eq!(classifier_model_ids_for_sound_categories(birds_and_drone), vec![3, 4, 5]);
    }

    #[test]
    fn labels_map_by_model_and_unknown_models_are_refused() {
        let gun = reportable_sound_category_of_label(3, "Gun".into(), Some("Anthropogenic".into())).unwrap();
        assert_eq!(gun, Some(FieldReportableSoundCategory::GunshotExplosion));
        assert_eq!(reportable_sound_category_of_label(5, "coyote".into(), None).unwrap(), None);
        assert!(reportable_sound_category_of_label(99, "drone".into(), None).is_err());
    }
}
