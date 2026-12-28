use crate::api::MapOverlay;
use crate::recording::RecordingSession;
use crate::workspace::zones::draft::ZoneDraft;
use leptos::prelude::{Effect, Get, Memo, RwSignal, StoredValue, Track as _};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub mod alert_feed;
pub mod alert_status_changes;
mod detection;
mod detection_wire;
pub use detection_wire::SimilarDetectionMatch;
pub mod entities;
pub mod feed_health;
pub mod feeds;
pub mod location_evidence;
pub mod models;
pub mod review_drafts;
pub mod selection;
pub mod track_live_merge;
pub use detection::{Detection, ReviewState};
pub use entities::{BirdEntity, BirdEntityEvent};
pub use feed_health::{FeedHealthSignals, PolledFeed};
pub use feeds::*;
pub use location_evidence::LocationEvidence;
pub use models::*;
pub use review_drafts::ReviewDrafts;
pub use selection::{CallFromAddress, CopItemKind, CopRecord, CopSelection, SelectedCopItem};
pub use track_live_merge::{LiveTrackLedger, TrackRemovedEvent};

#[derive(Clone, Debug, PartialEq, Default)]
pub enum WsStatus {
    /// The first attempt has no outcome yet.
    #[default]
    Connecting,
    Connected,
    Reconnecting,
    Disconnected,
}

// ── Filter state for WS server-side filtering ───────────────────

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct FilterState {
    pub show_tracks: bool,
    pub show_detections: bool,
    pub show_alerts: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MapContextMenuState {
    pub lat: f64,
    pub lon: f64,
    pub screen_x: f64,
    pub screen_y: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct MapLayerVisibility {
    pub nodes: bool,
    pub tracks: bool,
    pub detections: bool,
    pub omni: bool,
    pub zones: bool,
    pub overlays: bool,
    pub acoustic: bool,
    /// Field Mode bird entities (fans + points). Defaulted so saved prefs from
    /// before the layer existed still load.
    #[serde(default = "default_layer_visible")]
    pub bird_entities: bool,
}

fn default_layer_visible() -> bool {
    true
}

impl Default for MapLayerVisibility {
    fn default() -> Self {
        Self {
            nodes: true,
            tracks: true,
            detections: true,
            omni: true,
            zones: true,
            overlays: true,
            acoustic: true,
            bird_entities: true,
        }
    }
}

impl MapLayerVisibility {
    pub fn load() -> Self {
        crate::prefs::get_json(crate::prefs::KEY_LAYERS).unwrap_or_default()
    }

    pub fn save(&self) {
        crate::prefs::set_json(crate::prefs::KEY_LAYERS, self);
    }
}

// ── AppState ────────────────────────────────────────────────────

/// **LiveState** — signals fed by WS + periodic polling. Always live.
/// **QueryCache** is a separate concern (see `query_cache.rs` / page-local).
/// The router owns the "active page" — no `active_tab` lives here anymore.
#[derive(Clone)]
pub struct AppState {
    pub nodes: RwSignal<Vec<NodeStatus>>,
    /// Camera-capable nodes (`ptz_camera`), derived from `nodes`. Shared source of
    /// truth for PTZ UI (map context menu, track panel) so the filter isn't duplicated.
    pub ptz_nodes: Memo<Vec<NodeStatus>>,
    pub tracks: RwSignal<Vec<Track>>,
    /// Which tracks were live-updated / removed, so the REST poll merges into
    /// `tracks` instead of replacing it (see `track_live_merge`).
    pub track_live_ledger: StoredValue<LiveTrackLedger>,
    pub detections: RwSignal<VecDeque<Detection>>,
    pub omni_detection_summaries: RwSignal<Vec<NodeOmniDetectionSummary>>,
    pub alerts: RwSignal<VecDeque<Alert>>,
    pub zones: RwSignal<Vec<ZoneSpec>>,
    pub zone_occupancy: RwSignal<Vec<ZoneOccupancyState>>,
    pub overlays: RwSignal<Vec<MapOverlay>>,
    pub modality: ModalityFeeds,
    pub live_heatmap_enabled: RwSignal<bool>,
    pub live_heatmap_window: RwSignal<String>,
    pub live_heatmap_refresh_tick: RwSignal<u64>,
    pub live_heatmap_request_generation: RwSignal<u64>,
    pub live_heatmap_bin_count: RwSignal<usize>,
    pub live_heatmap_error: RwSignal<Option<String>>,
    pub map_layers: RwSignal<MapLayerVisibility>,
    pub config: RwSignal<Option<ConfigSnapshot>>,
    pub cop_status: RwSignal<Option<CopStatus>>,
    pub fusion_status: RwSignal<Option<FusionStatus>>,
    pub ws_status: RwSignal<WsStatus>,
    pub filter: RwSignal<FilterState>,
    pub theme: RwSignal<String>,
    pub audio_drawer_open: RwSignal<bool>,
    pub audio_drawer_detection_id: RwSignal<Option<String>>,
    pub audio_drawer_track_id: RwSignal<Option<String>>,
    /// Active recording session — persists across navigation so the backend
    /// session isn't lost if the user leaves the recording page.
    pub active_recording: RwSignal<Option<RecordingSession>>,
    /// Incremented when a recording reaches a terminal state so consumers can
    /// reload persisted recording data without coupling to the controls.
    pub recordings_library_refresh_tick: RwSignal<u64>,
    /// The clicked item. Only a click, a link or closing it changes this; use
    /// `select_cop_item` and `clear_cop_selection`.
    pub selected_cop_item: RwSignal<Option<CopSelection>>,
    /// The row or map item under the pointer; use `begin_cop_hover` and
    /// `end_cop_hover`.
    pub hovered_cop_item: RwSignal<Option<CopSelection>>,
    /// The row with the keyboard focus; use `begin_cop_focus` and `end_cop_focus`.
    /// Apart from the hover, so that a passing mouse does not end it.
    pub focused_cop_item: RwSignal<Option<CopSelection>>,
    /// The call the address of the live map names; the live lists may not hold it (`pages/cop.rs`).
    pub call_from_address: RwSignal<Option<CallFromAddress>>,
    /// The selection with its record, which stays after it left the feeds.
    pub selected_item: Memo<Option<SelectedCopItem>>,
    /// Unsaved reviews, one per detection id. First used by 1A.
    #[allow(dead_code)]
    pub review_drafts: RwSignal<ReviewDrafts>,
    /// Loading, last error and last success of each polled feed.
    pub feed_health: FeedHealthSignals,
    /// Alerts handled on this page, which running requests do not know of yet.
    pub alert_status_changes: RwSignal<alert_status_changes::AlertStatusChanges>,
    /// The server's number of open alerts, from the last summary that no such change overlapped.
    pub open_alert_summary: RwSignal<Option<alert_status_changes::OpenAlertSummary>>,
    pub map_context_menu: RwSignal<Option<MapContextMenuState>>,
    /// The zone being drawn or reshaped on the map.
    pub zone_draft: RwSignal<Option<ZoneDraft>>,
    /// Outbound Home Assistant bridge state. Pushed on transition by the server;
    /// the Settings page also polls while mounted so it stays correct with the
    /// websocket down.
    pub hass_status: RwSignal<Option<HassBridgeStatus>>,
    /// Field Mode bird entities, newest first; `bird_entities_enabled` mirrors
    /// the server's `entity_reporting_enabled` (tray + spatial-only map).
    pub bird_entities: RwSignal<Vec<BirdEntity>>,
    pub bird_entities_enabled: RwSignal<bool>,
}

impl AppState {
    pub fn new() -> Self {
        let nodes: RwSignal<Vec<NodeStatus>> = RwSignal::new(vec![]);
        let ptz_nodes = Memo::new(move |_| {
            nodes
                .get()
                .into_iter()
                .filter(|node| node.has_capability("ptz_camera"))
                .collect::<Vec<_>>()
        });
        let tracks = RwSignal::new(vec![]);
        let detections = RwSignal::new(VecDeque::new());
        let alerts = RwSignal::new(VecDeque::new());
        let zones = RwSignal::new(vec![]);
        let bird_entities = RwSignal::new(vec![]);
        let selected_cop_item = RwSignal::new(None);
        let call_from_address = RwSignal::new(None);
        let selected_item = selection::selected_item_memo(
            selected_cop_item,
            selection::CopRecordFeeds { tracks, detections, alerts, nodes, zones, bird_entities },
            call_from_address,
        );
        // Keeps the memo running while no view shows the selection.
        Effect::new(move |_| selected_item.track());
        Self {
            nodes,
            ptz_nodes,
            tracks,
            track_live_ledger: StoredValue::new(LiveTrackLedger::default()),
            detections,
            omni_detection_summaries: RwSignal::new(vec![]),
            alerts,
            zones,
            zone_occupancy: RwSignal::new(vec![]),
            overlays: RwSignal::new(vec![]),
            modality: ModalityFeeds::new(),
            live_heatmap_enabled: RwSignal::new(false),
            live_heatmap_window: RwSignal::new("1h".to_string()),
            live_heatmap_refresh_tick: RwSignal::new(0),
            live_heatmap_request_generation: RwSignal::new(0),
            live_heatmap_bin_count: RwSignal::new(0),
            live_heatmap_error: RwSignal::new(None),
            map_layers: RwSignal::new(MapLayerVisibility::load()),
            config: RwSignal::new(None),
            cop_status: RwSignal::new(None),
            fusion_status: RwSignal::new(None),
            ws_status: RwSignal::new(WsStatus::default()),
            filter: RwSignal::new(FilterState::default()),
            theme: RwSignal::new(crate::prefs::current_theme()),
            audio_drawer_open: RwSignal::new(false),
            audio_drawer_detection_id: RwSignal::new(None),
            audio_drawer_track_id: RwSignal::new(None),
            active_recording: RwSignal::new(None),
            recordings_library_refresh_tick: RwSignal::new(0),
            selected_cop_item,
            hovered_cop_item: RwSignal::new(None),
            focused_cop_item: RwSignal::new(None),
            call_from_address,
            selected_item,
            review_drafts: RwSignal::new(ReviewDrafts::default()),
            feed_health: FeedHealthSignals::new(),
            alert_status_changes: RwSignal::new(Default::default()),
            open_alert_summary: RwSignal::new(None),
            map_context_menu: RwSignal::new(None),
            zone_draft: RwSignal::new(None),
            hass_status: RwSignal::new(None),
            bird_entities,
            bird_entities_enabled: RwSignal::new(false),
        }
    }
}

// ── Live event enum ─────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LiveEvent {
    Detection(Detection),
    Alert(Alert),
    /// Flat `Track` next to `"type"` (`live_track_event_shapes.build_track_update_event`).
    TrackUpdate(Track),
    TrackRemoved(TrackRemovedEvent),
    ConfigUpdated {
        config: ConfigSnapshot,
    },
    NodeCapabilityStatus(NodeCapabilityStatusEvent),
    NodeUpdated(NodeUpdatedEvent),
    RecordingStatus {
        session: RecordingSession,
    },
    OverlayUpdated {
        #[serde(rename = "overlay_id")]
        _overlay_id: Option<String>,
    },
    RulesUpdated,
    SetFilter,
    BitReport {
        #[serde(rename = "node_id")]
        _node_id: String,
    },
    Transcript {
        transcript: TranscriptEvent,
    },
    HassStatus {
        status: HassBridgeStatus,
    },
    Entity(BirdEntityEvent),
    /// Catch-all for server events this build does not know about.
    ///
    /// Without it, every unrecognized `type` fails the whole enum's
    /// deserialization and logs a parse warning — which is exactly what happens
    /// when the backend gains an event (`hass_status`, `peer_track_snapshot`)
    /// that a not-yet-rebuilt frontend has never heard of. Unknown events are a
    /// normal version-skew condition, not an error.
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TranscriptEvent {
    pub id: String,
    pub node_id: Option<String>,
    #[allow(dead_code)]
    pub sensor_id: Option<String>,
    #[allow(dead_code)]
    pub start_ns: i64,
    pub end_ns: i64,
    pub text: String,
    #[allow(dead_code)]
    pub model: Option<String>,
    pub trigger_confidence: Option<f64>,
    #[allow(dead_code)]
    pub audio_path: Option<String>,
    #[allow(dead_code)]
    pub detection_id: Option<String>,
    #[allow(dead_code)]
    pub created_ns: i64,
}

pub const MAX_FEED_LEN: usize = 50;
