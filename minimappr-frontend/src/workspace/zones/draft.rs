//! The zone being drawn or reshaped, before anything is sent. It lives in
//! `AppState`, so polls do not touch it and leaving the page does not lose it.

use super::outline::{open_outline, outline_problem, square_around, values_after_position, OutlinePoint, MIN_OUTLINE_POINTS};
use super::usage::UsageSentence;
use super::zone_id::zone_id_problem;
use crate::api::{SaveOffer, UnansweredSaves, ZoneChange};
use crate::state::ZoneSpec;
use serde_json::json;

mod saving;

pub const DEFAULT_ZONE_TYPE: &str = "interest_zone";
/// Wire value, name, and what the server does with it.
pub const ZONE_TYPES: [(&str, &str, &str); 4] = [
    ("interest_zone", "Interest", "Marks an area. Sounds in it are handled as anywhere else."),
    ("alert_zone", "Alert", "An area that needs attention. Alerts still need a rule that names it."),
    ("exclusion_zone", "Exclusion", "Sounds located in it are discarded and never reported."),
    ("coverage_zone", "Coverage", "Marks the area the sensors cover."),
];

#[derive(Clone, Debug, PartialEq)]
pub struct NewZoneDetails {
    pub id: String,
    pub name: String,
    pub zone_type: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ZoneDraftPurpose {
    NewZone(NewZoneDetails),
    /// `known_polygon` is what the server had when the edit began.
    Reshape { zone_id: String, name: String, known_polygon: Vec<Vec<f64>> },
}

/// A square that was placed and not touched since; its size can still be typed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarterSquare {
    pub center: OutlinePoint,
    pub half_width_m: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum SaveStep {
    #[default]
    Editing,
    Saving,
    /// Something depends on the zone; the person decides with this in view.
    NeedsConfirmation(Vec<UsageSentence>),
}

/// What was done to the points on the map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OutlineEvent {
    Add(OutlinePoint),
    Insert(usize, OutlinePoint),
    Move(usize, OutlinePoint),
    Select(usize),
    Remove(usize),
}

impl OutlineEvent {
    /// The words of `beginZoneDraft` in `maplibre-interop.js`.
    pub fn from_js(kind: &str, index: usize, point: OutlinePoint) -> Option<Self> {
        match kind {
            "add" => Some(Self::Add(point)),
            "insert" => Some(Self::Insert(index, point)),
            "move" => Some(Self::Move(index, point)),
            "select" => Some(Self::Select(index)),
            "remove" => Some(Self::Remove(index)),
            _ => None,
        }
    }
}

/// The fields are private: whatever a control, the map or a key asks for goes through a
/// method, and none of these changes anything while a save runs. Else its answer would
/// meet another draft than the one that was sent.
#[derive(Clone, Debug, PartialEq)]
pub struct ZoneDraft {
    purpose: ZoneDraftPurpose,
    points: Vec<OutlinePoint>,
    /// An altitude, for points that had one; one entry for each of `points`.
    values_after_position: Vec<Vec<f64>>,
    selected_point: Option<usize>,
    square: Option<StarterSquare>,
    /// Why the size typed for `square` is none: the square on the map is not what the field says.
    square_size_problem: Option<String>,
    step: SaveStep,
    /// Why the last save did not happen.
    problem: Option<String>,
    /// What the person can choose with `problem` in view.
    offer: Option<SaveOffer>,
    unanswered: UnansweredSaves,
}

impl ZoneDraft {
    fn of(purpose: ZoneDraftPurpose, points: Vec<OutlinePoint>) -> Self {
        let values_after_position = vec![vec![]; points.len()];
        Self {
            purpose,
            points,
            values_after_position,
            selected_point: None,
            square: None,
            square_size_problem: None,
            step: SaveStep::Editing,
            problem: None,
            offer: None,
            unanswered: UnansweredSaves::default(),
        }
    }

    pub fn new_zone(id: String) -> Self {
        let details = NewZoneDetails { id, name: String::new(), zone_type: DEFAULT_ZONE_TYPE.to_string() };
        Self::of(ZoneDraftPurpose::NewZone(details), vec![])
    }

    pub fn reshape(zone: &ZoneSpec) -> Self {
        let purpose = ZoneDraftPurpose::Reshape {
            zone_id: zone.id.clone(),
            name: zone.name.clone(),
            known_polygon: zone.polygon_geo.clone(),
        };
        Self {
            values_after_position: values_after_position(&zone.polygon_geo),
            ..Self::of(purpose, open_outline(&zone.polygon_geo))
        }
    }

    pub fn purpose(&self) -> &ZoneDraftPurpose {
        &self.purpose
    }

    pub fn points(&self) -> &[OutlinePoint] {
        &self.points
    }

    pub fn selected_point(&self) -> Option<usize> {
        self.selected_point
    }

    pub fn square(&self) -> Option<StarterSquare> {
        self.square
    }

    pub fn step(&self) -> &SaveStep {
        &self.step
    }

    pub fn problem(&self) -> Option<&str> {
        self.problem.as_deref()
    }

    /// How the line about a save that was not sent begins.
    pub fn not_saved(&self) -> &'static str {
        self.unanswered.not_saved()
    }

    pub fn offer(&self) -> Option<SaveOffer> {
        self.offer
    }

    fn clear_problem(&mut self) {
        self.problem = None;
        self.offer = None;
    }

    /// Closing the page now would lose something.
    pub fn has_changes(&self) -> bool {
        match &self.purpose {
            ZoneDraftPurpose::NewZone(details) => {
                !self.points.is_empty() || !details.name.trim().is_empty() || details.zone_type != DEFAULT_ZONE_TYPE
            }
            ZoneDraftPurpose::Reshape { known_polygon, .. } => {
                self.points != open_outline(known_polygon) || !self.unanswered.sent.is_empty()
            }
        }
    }

    pub fn new_zone_details(&self) -> Option<&NewZoneDetails> {
        match &self.purpose {
            ZoneDraftPurpose::NewZone(details) => Some(details),
            ZoneDraftPurpose::Reshape { .. } => None,
        }
    }

    /// Typing in the form of a new zone.
    pub fn edit_details(&mut self, edit: impl FnOnce(&mut NewZoneDetails)) {
        if self.is_saving() {
            return;
        }
        if let ZoneDraftPurpose::NewZone(details) = &mut self.purpose {
            edit(details);
            self.clear_problem();
        }
    }

    pub fn is_saving(&self) -> bool {
        self.step == SaveStep::Saving
    }

    /// Reshaping adds points only on a side: a stray click must not change the zone.
    pub fn map_clicks_add_points(&self) -> bool {
        match &self.purpose {
            ZoneDraftPurpose::NewZone(_) => true,
            ZoneDraftPurpose::Reshape { known_polygon, .. } => open_outline(known_polygon).len() < MIN_OUTLINE_POINTS,
        }
    }

    pub fn place_square(&mut self, square: StarterSquare) {
        if self.is_saving() {
            return;
        }
        self.points = square_around(square.center, square.half_width_m);
        self.values_after_position = vec![vec![]; self.points.len()];
        self.points_changed(None);
        self.square = Some(square);
    }

    pub fn set_square_size_problem(&mut self, problem: Option<String>) {
        if !self.is_saving() {
            self.square_size_problem = problem;
        }
    }

    /// The answer "no" to `SaveStep::NeedsConfirmation`.
    pub fn back_to_drawing(&mut self) {
        if !self.is_saving() {
            self.step = SaveStep::Editing;
        }
    }

    fn points_changed(&mut self, selected_point: Option<usize>) {
        self.selected_point = selected_point;
        self.square = None;
        self.square_size_problem = None;
        self.step = SaveStep::Editing;
        self.clear_problem();
    }

    /// Events that do not fit the points are ignored, and all while a save runs.
    pub fn apply(&mut self, event: OutlineEvent) {
        if self.is_saving() {
            return;
        }
        let count = self.points.len();
        match event {
            OutlineEvent::Add(point) if self.map_clicks_add_points() => {
                self.points.push(point);
                self.values_after_position.push(vec![]);
                self.points_changed(Some(count));
            }
            OutlineEvent::Insert(index, point) if index <= count => {
                self.points.insert(index, point);
                self.values_after_position.insert(index, vec![]);
                self.points_changed(Some(index));
            }
            OutlineEvent::Move(index, point) if index < count => {
                self.points[index] = point;
                self.points_changed(Some(index));
            }
            OutlineEvent::Remove(index) if index < count => {
                self.points.remove(index);
                self.values_after_position.remove(index);
                self.points_changed((count > 1).then(|| index.saturating_sub(1)));
            }
            OutlineEvent::Select(index) if index < count => self.selected_point = Some(index),
            _ => {}
        }
    }

    /// `None`: nothing was changed, so there is nothing to send.
    pub fn change_to_save(&self) -> Result<Option<ZoneChange>, String> {
        if let ZoneDraftPurpose::Reshape { known_polygon, .. } = &self.purpose {
            // After a save without an answer the server may hold another outline.
            if self.points == open_outline(known_polygon) && self.unanswered.sent.is_empty() {
                return Ok(None);
            }
        }
        if let Some(details) = self.new_zone_details() {
            if details.name.trim().is_empty() {
                return Err("Enter a name for the zone.".to_string());
            }
            if let Some(problem) = zone_id_problem(&details.id) {
                return Err(problem);
            }
        }
        if let Some(problem) = self.square_size_problem.clone().or_else(|| outline_problem(&self.points)) {
            return Err(problem);
        }
        let polygon = self
            .points
            .iter()
            .zip(&self.values_after_position)
            .map(|(point, further)| [point.as_slice(), further].concat())
            .collect();
        Ok(Some(match &self.purpose {
            ZoneDraftPurpose::NewZone(details) => ZoneChange::Create {
                zone: ZoneSpec {
                    id: details.id.trim().to_string(),
                    name: details.name.trim().to_string(),
                    zone_type: details.zone_type.clone(),
                    polygon_geo: polygon,
                    properties: json!({}),
                    created_ns: None,
                },
                unanswered: self.unanswered.clone(),
            },
            ZoneDraftPurpose::Reshape { zone_id, known_polygon, .. } => ZoneChange::Reshape {
                zone_id: zone_id.clone(),
                known_polygon: known_polygon.clone(),
                new_polygon: polygon,
                unanswered: self.unanswered.clone(),
            },
        }))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(super) fn pond() -> ZoneSpec {
        let zones: Vec<ZoneSpec> = serde_json::from_str(include_str!("../../../tests/ux/fixtures/zones.json")).unwrap();
        zones.into_iter().find(|zone| zone.id == "zone-pond").unwrap()
    }

    pub(super) fn named_square() -> ZoneDraft {
        let mut draft = ZoneDraft::new_zone("zone-1".to_string());
        draft.edit_details(|details| details.name = " Yard ".to_string());
        draft.place_square(StarterSquare { center: [40.0, -88.0], half_width_m: 25.0 });
        draft
    }

    #[test]
    fn a_new_zone_is_drawn_point_by_point() {
        let mut draft = ZoneDraft::new_zone("zone-1".to_string());
        assert_eq!(draft.change_to_save(), Err("Enter a name for the zone.".to_string()));
        draft.edit_details(|details| details.name = "Yard".to_string());
        for point in [[40.0, -88.0], [40.0, -87.999], [40.001, -87.999]] {
            assert!(draft.change_to_save().unwrap_err().contains("at least 3 points"));
            draft.apply(OutlineEvent::Add(point));
        }
        assert_eq!(draft.selected_point, Some(2));
        let Ok(Some(ZoneChange::Create { zone, .. })) = draft.change_to_save() else { panic!("expected a new zone") };
        assert_eq!(zone.polygon_geo, vec![vec![40.0, -88.0], vec![40.0, -87.999], vec![40.001, -87.999]]);
        draft.apply(OutlineEvent::Remove(2));
        assert_eq!((draft.points.len(), draft.selected_point), (2, Some(1)));
    }

    #[test]
    fn a_square_can_be_resized_until_a_point_is_touched() {
        let mut draft = named_square();
        assert!(draft.square.is_some());
        draft.apply(OutlineEvent::Select(1));
        assert!(draft.square.is_some());
        draft.apply(OutlineEvent::Move(1, [40.0, -87.99]));
        assert_eq!(draft.square, None);
        assert_eq!(draft.points[1], [40.0, -87.99]);
    }

    #[test]
    fn a_square_is_not_saved_while_its_typed_size_is_none() {
        let mut draft = named_square();
        draft.square_size_problem = Some("Half-width: enter a number".to_string());
        assert_eq!(draft.change_to_save(), Err("Half-width: enter a number".to_string()));
        draft.apply(OutlineEvent::Move(0, [39.9, -88.1]));
        assert!(draft.change_to_save().is_ok(), "the outline is no longer that square");
    }

    #[test]
    fn reshaping_changes_points_only_where_asked() {
        let mut draft = ZoneDraft::reshape(&pond());
        assert_eq!(draft.change_to_save(), Ok(None));
        draft.apply(OutlineEvent::Add([1.0, 1.0]));
        assert_eq!(draft.change_to_save(), Ok(None), "a click beside the outline changes nothing");
        draft.apply(OutlineEvent::Insert(1, [39.9999, -88.0]));
        draft.apply(OutlineEvent::Move(9, [0.0, 0.0]));
        let Ok(Some(ZoneChange::Reshape { new_polygon, .. })) = draft.change_to_save() else {
            panic!("expected a new outline")
        };
        assert_eq!((new_polygon.len(), &new_polygon[1]), (5, &vec![39.9999, -88.0]));
        draft.apply(OutlineEvent::Remove(1));
        assert_eq!(draft.change_to_save(), Ok(None), "back as it was");
    }

    #[test]
    fn altitudes_stay_with_their_points() {
        let mut zone = pond();
        for (index, point) in zone.polygon_geo.iter_mut().enumerate() {
            point.push(210.0 + index as f64);
        }
        let mut draft = ZoneDraft::reshape(&zone);
        assert_eq!(draft.change_to_save(), Ok(None));
        draft.apply(OutlineEvent::Insert(1, [39.9999, -88.0]));
        draft.apply(OutlineEvent::Move(2, [39.9998, -87.9]));
        draft.apply(OutlineEvent::Remove(0));
        let Ok(Some(ZoneChange::Reshape { new_polygon, .. })) = draft.change_to_save() else {
            panic!("expected a new outline")
        };
        assert_eq!(new_polygon[..2], [vec![39.9999, -88.0], vec![39.9998, -87.9, 211.0]]);
        assert_eq!(new_polygon[2..], zone.polygon_geo[2..]);
    }

    #[test]
    fn a_zone_stored_without_an_outline_can_be_drawn() {
        let mut draft = ZoneDraft::reshape(&ZoneSpec { polygon_geo: vec![], ..pond() });
        draft.apply(OutlineEvent::Add([40.0, -88.0]));
        assert_eq!(draft.points.len(), 1);
    }
}
