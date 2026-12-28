//! What is selected and what is hovered on the live map page.
//!
//! Two signals on purpose: hovering a row only highlights it and can never
//! replace or clear the selection. The selection keeps a copy of its record, so
//! it stays readable after the record leaves the feeds.

use super::entities::BirdEntity;
use super::models::{Alert, NodeStatus, Track, ZoneSpec};
use super::{AppState, Detection};
use leptos::prelude::*;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopItemKind {
    Track,
    Detection,
    Alert,
    Node,
    Zone,
    Bird,
}

impl CopItemKind {
    pub fn as_js_kind(self) -> &'static str {
        match self {
            Self::Track => "track",
            Self::Detection => "detection",
            Self::Alert => "alert",
            Self::Node => "node",
            Self::Zone => "zone",
            Self::Bird => "bird",
        }
    }

    pub fn as_label(self) -> &'static str {
        match self {
            Self::Track => "Track",
            Self::Detection => "Detection",
            Self::Alert => "Alert",
            Self::Node => "Node",
            Self::Zone => "Zone",
            Self::Bird => "Source",
        }
    }

    pub fn from_js_kind(kind: &str) -> Option<Self> {
        match kind {
            "track" => Some(Self::Track),
            "detection" => Some(Self::Detection),
            "alert" => Some(Self::Alert),
            "node" => Some(Self::Node),
            "zone" => Some(Self::Zone),
            "bird" => Some(Self::Bird),
            _ => None,
        }
    }
}

/// One item by kind and id; a bird by its entity id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopSelection {
    pub kind: CopItemKind,
    pub id: String,
}

impl CopSelection {
    pub fn new(kind: CopItemKind, id: impl Into<String>) -> Self {
        Self { kind, id: id.into() }
    }
}

// At most one lives at a time, so the size difference costs nothing.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq)]
pub enum CopRecord {
    Track(Track),
    Detection(Detection),
    Alert(Alert),
    Node(NodeStatus),
    Zone(ZoneSpec),
    Bird(BirdEntity),
}

/// The selection with the newest copy of its record.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectedCopItem {
    pub selection: CopSelection,
    /// `None` when the record was in no feed since it was selected.
    pub record: Option<CopRecord>,
    /// False: `record` is the last known copy and no longer updates.
    pub is_in_feed: bool,
}

/// What the server answered about the call an address names.
#[derive(Clone, Debug, PartialEq)]
pub enum CallLookup {
    Loading,
    Found(Box<Detection>),
    /// No longer stored.
    Gone,
    Failed { reason: String },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CallFromAddress {
    pub id: String,
    attempt: u32,
    pub lookup: CallLookup,
}

impl CallFromAddress {
    pub fn new(id: String) -> Self {
        Self { id, attempt: 0, lookup: CallLookup::Loading }
    }

    /// Another value for each request that is to be sent.
    pub fn request(&self) -> (String, u32) {
        (self.id.clone(), self.attempt)
    }

    pub fn try_again(&mut self) {
        self.attempt = self.attempt.wrapping_add(1);
        self.lookup = CallLookup::Loading;
    }

    fn is_selected_by(&self, selection: &CopSelection) -> bool {
        selection.kind == CopItemKind::Detection && selection.id == self.id
    }
}

/// The feeds a selected record is looked up in.
#[derive(Clone, Copy)]
pub struct CopRecordFeeds {
    pub tracks: RwSignal<Vec<Track>>,
    pub detections: RwSignal<VecDeque<Detection>>,
    pub alerts: RwSignal<VecDeque<Alert>>,
    pub nodes: RwSignal<Vec<NodeStatus>>,
    pub zones: RwSignal<Vec<ZoneSpec>>,
    pub bird_entities: RwSignal<Vec<BirdEntity>>,
}

fn find_record<'a, T: Clone + 'a>(
    records: impl IntoIterator<Item = &'a T>,
    id_of: impl Fn(&T) -> &str,
    id: &str,
) -> Option<T> {
    records.into_iter().find(|record| id_of(record) == id).cloned()
}

impl CopRecordFeeds {
    /// Tracks only the feed of the selection's own kind.
    pub fn find(&self, selection: &CopSelection) -> Option<CopRecord> {
        let id = selection.id.as_str();
        match selection.kind {
            CopItemKind::Track => self
                .tracks
                .with(|items| find_record(items, |item| &item.track_id, id))
                .map(CopRecord::Track),
            CopItemKind::Detection => self
                .detections
                .with(|items| find_record(items, |item| &item.event_id, id))
                .map(CopRecord::Detection),
            CopItemKind::Alert => self
                .alerts
                .with(|items| find_record(items, |item| &item.alert_id, id))
                .map(CopRecord::Alert),
            CopItemKind::Node => self
                .nodes
                .with(|items| find_record(items, |item| &item.node_id, id))
                .map(CopRecord::Node),
            CopItemKind::Zone => self
                .zones
                .with(|items| find_record(items, |item| &item.id, id))
                .map(CopRecord::Zone),
            CopItemKind::Bird => self
                .bird_entities
                .with(|items| find_record(items, |item| &item.id, id))
                .map(CopRecord::Bird),
        }
    }
}

fn keep_last_known_record(
    previous: Option<&SelectedCopItem>,
    selection: Option<CopSelection>,
    record_in_feed: Option<CopRecord>,
    lookup: Option<&CallLookup>,
) -> Option<SelectedCopItem> {
    let selection = selection?;
    let is_in_feed = record_in_feed.is_some();
    let last_known = || {
        previous.filter(|previous| previous.selection == selection).and_then(|previous| previous.record.clone())
    };
    let record = record_in_feed.or_else(|| match lookup {
        Some(CallLookup::Found(call)) => Some(CopRecord::Detection((**call).clone())),
        // A record of what is no longer stored would offer to play and review it.
        Some(CallLookup::Gone) => None,
        Some(CallLookup::Loading | CallLookup::Failed { .. }) | None => last_known(),
    });
    Some(SelectedCopItem { selection, record, is_in_feed })
}

/// A memo runs only while something reads it, so the caller must keep it
/// observed; otherwise a record that leaves while no view shows it is lost.
pub fn selected_item_memo(
    selected: RwSignal<Option<CopSelection>>,
    feeds: CopRecordFeeds,
    call_from_address: RwSignal<Option<CallFromAddress>>,
) -> Memo<Option<SelectedCopItem>> {
    Memo::new(move |previous: Option<&Option<SelectedCopItem>>| {
        let selection = selected.get();
        let record_in_feed = selection.as_ref().and_then(|selection| feeds.find(selection));
        call_from_address.with(|call| {
            let lookup = call
                .as_ref()
                .filter(|call| selection.as_ref().is_some_and(|selection| call.is_selected_by(selection)))
                .map(|call| &call.lookup);
            keep_last_known_record(previous.and_then(Option::as_ref), selection.clone(), record_in_feed, lookup)
        })
    })
}

/// A leave event may arrive after the next row's enter event, so it only ends
/// the hover it belongs to.
fn hover_after_leaving(hovered: Option<CopSelection>, left: &CopSelection) -> Option<CopSelection> {
    hovered.filter(|hovered| hovered != left)
}

impl AppState {
    pub fn select_cop_item(&self, kind: CopItemKind, id: impl Into<String>) {
        self.selected_cop_item.set(Some(CopSelection::new(kind, id)));
    }

    pub fn clear_cop_selection(&self) {
        self.selected_cop_item.set(None);
    }

    pub fn begin_cop_hover(&self, kind: CopItemKind, id: impl Into<String>) {
        self.hovered_cop_item.set(Some(CopSelection::new(kind, id)));
    }

    pub fn end_cop_hover(&self, kind: CopItemKind, id: impl Into<String>) {
        let left = CopSelection::new(kind, id);
        self.hovered_cop_item
            .update(|hovered| *hovered = hover_after_leaving(hovered.take(), &left));
    }

    pub fn begin_cop_focus(&self, kind: CopItemKind, id: impl Into<String>) {
        self.focused_cop_item.set(Some(CopSelection::new(kind, id)));
    }

    pub fn end_cop_focus(&self, kind: CopItemKind, id: impl Into<String>) {
        let left = CopSelection::new(kind, id);
        self.focused_cop_item
            .update(|focused| *focused = hover_after_leaving(focused.take(), &left));
    }

    /// What the map highlights: the hovered item, else the focused, else the selected one.
    pub fn highlighted_cop_item(&self) -> Option<CopSelection> {
        self.hovered_cop_item
            .get()
            .or_else(|| self.focused_cop_item.get())
            .or_else(|| self.selected_cop_item.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detection(event_id: &str, label: &str) -> Detection {
        Detection {
            event_id: event_id.to_string(),
            label: Some(label.to_string()),
            ..Detection::default()
        }
    }

    fn feeds() -> CopRecordFeeds {
        CopRecordFeeds {
            tracks: RwSignal::new(vec![]),
            detections: RwSignal::new(VecDeque::new()),
            alerts: RwSignal::new(VecDeque::new()),
            nodes: RwSignal::new(vec![]),
            zones: RwSignal::new(vec![]),
            bird_entities: RwSignal::new(vec![]),
        }
    }

    #[test]
    fn a_selected_record_survives_leaving_the_feed_and_never_becomes_another() {
        Owner::new().with(|| {
            let feeds = feeds();
            let selected = RwSignal::new(None);
            let item = selected_item_memo(selected, feeds, RwSignal::new(None));
            assert_eq!(item.get_untracked(), None);

            feeds.detections.set(VecDeque::from([detection("call-0", "American Robin")]));
            selected.set(Some(CopSelection::new(CopItemKind::Detection, "call-0")));
            assert!(item.get_untracked().unwrap().is_in_feed);

            feeds.detections.set(VecDeque::from([detection("call-9", "Blue Jay")]));
            let kept = item.get_untracked().unwrap();
            assert!(!kept.is_in_feed);
            assert_eq!(kept.record, Some(CopRecord::Detection(detection("call-0", "American Robin"))));

            selected.set(Some(CopSelection::new(CopItemKind::Detection, "gone")));
            assert_eq!(item.get_untracked().unwrap().record, None);
        });
    }

    #[test]
    fn a_call_from_the_address_is_known_without_the_feed_until_the_server_no_longer_has_it() {
        Owner::new().with(|| {
            let named = |lookup| Some(CallFromAddress { lookup, ..CallFromAddress::new("old".to_string()) });
            let found = CallLookup::Found(Box::new(detection("old", "Veery")));
            let (selected, from_address) = (RwSignal::new(None), RwSignal::new(named(found)));
            let item = selected_item_memo(selected, feeds(), from_address);
            selected.set(Some(CopSelection::new(CopItemKind::Detection, "other")));
            assert_eq!(item.get_untracked().unwrap().record, None);
            selected.set(Some(CopSelection::new(CopItemKind::Detection, "old")));
            assert!(item.get_untracked().unwrap().record.is_some());
            for lookup in [None, named(CallLookup::Loading), named(CallLookup::Failed { reason: "busy".into() })] {
                from_address.set(lookup);
                assert!(item.get_untracked().unwrap().record.is_some());
            }
            from_address.set(named(CallLookup::Gone));
            assert_eq!(item.get_untracked().unwrap().record, None);
        });
    }

    #[test]
    fn a_bird_is_selected_by_its_entity_id() {
        Owner::new().with(|| {
            let feeds = feeds();
            let bird: BirdEntity = serde_json::from_value(serde_json::json!({
                "id": "entity-1", "state": "heard_nearby", "species_top_label": "American Robin",
                "species_top_probability": 0.8, "first_heard_ns": 1, "last_heard_ns": 2, "last_pulse_ns": 2,
            }))
            .unwrap();
            feeds.bird_entities.set(vec![bird.clone()]);
            let kind = CopItemKind::from_js_kind(CopItemKind::Bird.as_js_kind()).unwrap();
            assert_eq!(feeds.find(&CopSelection::new(kind, "entity-1")), Some(CopRecord::Bird(bird)));
        });
    }

    #[test]
    fn a_late_leave_event_does_not_end_the_next_hover() {
        let robin = CopSelection::new(CopItemKind::Detection, "call-0");
        let sparrow = CopSelection::new(CopItemKind::Detection, "call-2");
        assert_eq!(hover_after_leaving(Some(sparrow.clone()), &robin), Some(sparrow));
        assert_eq!(hover_after_leaving(Some(robin.clone()), &robin), None);
    }
}
