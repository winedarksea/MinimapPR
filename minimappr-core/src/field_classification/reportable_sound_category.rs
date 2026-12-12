//! Reportable sound categories: what a session listens for, chosen by the
//! host separately from which models run. Each category says which Stage-1
//! trigger band it needs and which models serve it, and existing labels map
//! onto it (no new model):
//!
//! - Birds: BirdNET's Aves rows, YAMNet's bird classes.
//! - Drone: the drone head's `drone`, YAMNet's aircraft and light-engine
//!   classes, BirdNET's Anthropogenic `Engine` row.
//! - Gunshot and explosion: BirdNET's Anthropogenic `Gun`, `Explosion`,
//!   `Fireworks` and `Siren` rows (the server files all four as "security",
//!   `birdnet_label_categories.py`), YAMNet's gunfire, explosion and siren
//!   classes. Not yet scored on recordings: experimental.
//!
//! Labels are matched by name (case-insensitive), so a label table reorder
//! cannot silently refile a row.

use crate::classifier_chain::FieldPhoneClassifierBackend;
use crate::stage1::Stage1DetectionMode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ReportableSoundCategory {
    Birds,
    Drone,
    GunshotExplosion,
}

impl ReportableSoundCategory {
    pub const ALL: [Self; 3] = [Self::Birds, Self::Drone, Self::GunshotExplosion];

    /// The trigger band this category's sounds fall in: rotors, engines and
    /// blasts carry most energy below the Birds band's 1.5 kHz floor.
    pub fn stage1_detection_mode(self) -> Stage1DetectionMode {
        match self {
            Self::Birds => Stage1DetectionMode::Birds,
            Self::Drone | Self::GunshotExplosion => Stage1DetectionMode::LowBand,
        }
    }

    /// The models that must run for this category, in chain order. BirdNET's
    /// Engine / Gun / Explosion rows also count whenever BirdNET runs.
    pub fn classifier_backends(self) -> &'static [FieldPhoneClassifierBackend] {
        match self {
            Self::Birds => &[FieldPhoneClassifierBackend::Birdnet],
            Self::Drone => &[FieldPhoneClassifierBackend::Yamnet, FieldPhoneClassifierBackend::DroneHead],
            Self::GunshotExplosion => &[FieldPhoneClassifierBackend::Yamnet],
        }
    }
}

/// The distinct categories in the order given.
pub fn distinct_categories(categories: &[ReportableSoundCategory]) -> Vec<ReportableSoundCategory> {
    let mut distinct = Vec::new();
    for category in categories {
        if !distinct.contains(category) {
            distinct.push(*category);
        }
    }
    distinct
}

/// Stage-1 detectors to run, Birds first; the Birds detector runs only when
/// Birds is selected, the low-band one when any category needs it.
pub fn stage1_detection_modes_for_categories(categories: &[ReportableSoundCategory]) -> Vec<Stage1DetectionMode> {
    [Stage1DetectionMode::Birds, Stage1DetectionMode::LowBand]
        .into_iter()
        .filter(|mode| categories.iter().any(|category| category.stage1_detection_mode() == *mode))
        .collect()
}

/// Model ids the categories need, in chain order (BirdNET, YAMNet, drone head).
pub fn classifier_model_ids_for_categories(categories: &[ReportableSoundCategory]) -> Vec<u16> {
    [FieldPhoneClassifierBackend::Birdnet, FieldPhoneClassifierBackend::Yamnet, FieldPhoneClassifierBackend::DroneHead]
        .into_iter()
        .filter(|backend| categories.iter().any(|category| category.classifier_backends().contains(backend)))
        .map(FieldPhoneClassifierBackend::classifier_model_id)
        .collect()
}

/// Which label names belong to which category, per model.
#[derive(Debug, Clone, PartialEq)]
pub struct ReportableSoundCategoryLabelTable {
    /// BirdNET V3 labels CSV `taxon_group` of birds.
    pub birdnet_bird_taxon_group: &'static str,
    pub birdnet_drone_names: &'static [&'static str],
    pub birdnet_gunshot_explosion_names: &'static [&'static str],
    pub yamnet_bird_names: &'static [&'static str],
    pub yamnet_drone_names: &'static [&'static str],
    pub yamnet_gunshot_explosion_names: &'static [&'static str],
    /// Drone head metadata labels (its `coyote` row is no category).
    pub drone_head_drone_names: &'static [&'static str],
}

impl Default for ReportableSoundCategoryLabelTable {
    fn default() -> Self {
        Self {
            birdnet_bird_taxon_group: "Aves",
            birdnet_drone_names: &["Engine"],
            birdnet_gunshot_explosion_names: &["Gun", "Explosion", "Fireworks", "Siren"],
            yamnet_bird_names: &["Bird", "Bird vocalization, bird call, bird song", "Chirp, tweet"],
            yamnet_drone_names: &["Aircraft", "Aircraft engine", "Propeller, airscrew", "Helicopter", "Light engine (high frequency)"],
            yamnet_gunshot_explosion_names: &[
                "Explosion",
                "Gunshot, gunfire",
                "Machine gun",
                "Fusillade",
                "Artillery fire",
                "Cap gun",
                "Fireworks",
                "Firecracker",
                "Boom",
                "Siren",
                "Civil defense siren",
            ],
            drone_head_drone_names: &["drone"],
        }
    }
}

fn name_listed(names: &[&str], label_name: &str) -> bool {
    let wanted = label_name.trim();
    names.iter().any(|name| name.eq_ignore_ascii_case(wanted))
}

impl ReportableSoundCategoryLabelTable {
    /// The category a model's label reports, or None (a frog, speech, a
    /// coyote). `birdnet_taxon_group` is read for BirdNET labels only.
    pub fn category_of_label(
        &self,
        backend: FieldPhoneClassifierBackend,
        label_name: &str,
        birdnet_taxon_group: Option<&str>,
    ) -> Option<ReportableSoundCategory> {
        let (birds, drone, gunshot_explosion): (bool, bool, bool) = match backend {
            FieldPhoneClassifierBackend::Birdnet => (
                birdnet_taxon_group.is_some_and(|group| group.trim().eq_ignore_ascii_case(self.birdnet_bird_taxon_group)),
                name_listed(self.birdnet_drone_names, label_name),
                name_listed(self.birdnet_gunshot_explosion_names, label_name),
            ),
            FieldPhoneClassifierBackend::Yamnet => (
                name_listed(self.yamnet_bird_names, label_name),
                name_listed(self.yamnet_drone_names, label_name),
                name_listed(self.yamnet_gunshot_explosion_names, label_name),
            ),
            FieldPhoneClassifierBackend::DroneHead => (false, name_listed(self.drone_head_drone_names, label_name), false),
        };
        match (birds, drone, gunshot_explosion) {
            (true, _, _) => Some(ReportableSoundCategory::Birds),
            (_, true, _) => Some(ReportableSoundCategory::Drone),
            (_, _, true) => Some(ReportableSoundCategory::GunshotExplosion),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ReportableSoundCategory::{Birds, Drone, GunshotExplosion};

    #[test]
    fn low_band_runs_only_when_a_low_band_category_is_selected() {
        assert_eq!(stage1_detection_modes_for_categories(&[Birds]), vec![Stage1DetectionMode::Birds]);
        assert_eq!(
            stage1_detection_modes_for_categories(&[Drone, Birds]),
            vec![Stage1DetectionMode::Birds, Stage1DetectionMode::LowBand]
        );
        assert_eq!(stage1_detection_modes_for_categories(&[GunshotExplosion]), vec![Stage1DetectionMode::LowBand]);
    }

    #[test]
    fn categories_name_their_models_in_chain_order() {
        assert_eq!(classifier_model_ids_for_categories(&[Birds]), vec![3]);
        assert_eq!(classifier_model_ids_for_categories(&[Drone, Birds]), vec![3, 4, 5]);
        assert_eq!(classifier_model_ids_for_categories(&[GunshotExplosion]), vec![4]);
    }

    #[test]
    fn existing_labels_map_onto_categories_by_name() {
        let table = ReportableSoundCategoryLabelTable::default();
        let birdnet = FieldPhoneClassifierBackend::Birdnet;
        let yamnet = FieldPhoneClassifierBackend::Yamnet;
        assert_eq!(table.category_of_label(birdnet, "American Robin", Some("Aves")), Some(Birds));
        assert_eq!(table.category_of_label(birdnet, "Gun", Some("Anthropogenic")), Some(GunshotExplosion));
        assert_eq!(table.category_of_label(birdnet, "engine", Some("Anthropogenic")), Some(Drone));
        assert_eq!(table.category_of_label(birdnet, "Domestic Dog", Some("Mammalia")), None);
        assert_eq!(table.category_of_label(yamnet, "Gunshot, gunfire", None), Some(GunshotExplosion));
        assert_eq!(table.category_of_label(yamnet, "Helicopter", None), Some(Drone));
        assert_eq!(table.category_of_label(yamnet, "Speech", None), None);
        assert_eq!(table.category_of_label(FieldPhoneClassifierBackend::DroneHead, "drone", None), Some(Drone));
        assert_eq!(table.category_of_label(FieldPhoneClassifierBackend::DroneHead, "coyote", None), None);
    }
}
