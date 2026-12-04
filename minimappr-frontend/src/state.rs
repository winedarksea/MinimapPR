use crate::api::MapOverlay;
use crate::recording::RecordingSession;
use leptos::prelude::{Get, Memo, RwSignal, StoredValue};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

mod detection_wire;
pub use detection_wire::SimilarDetectionMatch;
pub mod entities;
pub mod feeds;
pub mod models;
pub mod track_live_merge;
pub use entities::{BirdEntity, BirdEntityEvent};
pub use feeds::*;
pub use models::*;
pub use track_live_merge::{LiveTrackLedger, TrackRemovedEvent};

#[derive(Clone, Debug, PartialEq, Default)]
pub enum WsStatus {
    Connected,
    Reconnecting,
    #[default]
    Disconnected,
}

// ── Filter state for WS server-side filtering ───────────────────

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct FilterState {
    pub show_tracks: bool,
    pub show_detections: bool,
    pub show_alerts: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopItemKind {
    Track,
    Detection,
    Alert,
    Node,
    Zone,
}

impl CopItemKind {
    pub fn as_js_kind(self) -> &'static str {
        match self {
            Self::Track => "track",
            Self::Detection => "detection",
            Self::Alert => "alert",
            Self::Node => "node",
            Self::Zone => "zone",
        }
    }

    pub fn as_label(self) -> &'static str {
        match self {
            Self::Track => "Track",
            Self::Detection => "Detection",
            Self::Alert => "Alert",
            Self::Node => "Node",
            Self::Zone => "Zone",
        }
    }

    pub fn from_js_kind(kind: &str) -> Option<Self> {
        match kind {
            "track" => Some(Self::Track),
            "detection" => Some(Self::Detection),
            "alert" => Some(Self::Alert),
            "node" => Some(Self::Node),
            "zone" => Some(Self::Zone),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopSelection {
    pub kind: CopItemKind,
    pub id: String,
    /// Clicks pin the selection; hover-only highlights clear on mouse leave.
    pub pinned: bool,
}

impl CopSelection {
    pub fn hovered(kind: CopItemKind, id: String) -> Self {
        Self {
            kind,
            id,
            pinned: false,
        }
    }

    pub fn pinned(kind: CopItemKind, id: String) -> Self {
        Self {
            kind,
            id,
            pinned: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MapContextMenuState {
    pub lat: f64,
    pub lon: f64,
    pub screen_x: f64,
    pub screen_y: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ZoneDraft {
    pub id: String,
    pub name: String,
    pub zone_type: String,
    pub center_lat: f64,
    pub center_lon: f64,
    pub radius_m: f64,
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
    /// COP item currently hovered or clicked; drives map and sidebar highlighting.
    pub selected_cop_item: RwSignal<Option<CopSelection>>,
    pub map_context_menu: RwSignal<Option<MapContextMenuState>>,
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
        Self {
            nodes,
            ptz_nodes,
            tracks: RwSignal::new(vec![]),
            track_live_ledger: StoredValue::new(LiveTrackLedger::default()),
            detections: RwSignal::new(VecDeque::new()),
            omni_detection_summaries: RwSignal::new(vec![]),
            alerts: RwSignal::new(VecDeque::new()),
            zones: RwSignal::new(vec![]),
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
            ws_status: RwSignal::new(WsStatus::Disconnected),
            filter: RwSignal::new(FilterState::default()),
            theme: RwSignal::new(crate::prefs::current_theme()),
            audio_drawer_open: RwSignal::new(false),
            audio_drawer_detection_id: RwSignal::new(None),
            audio_drawer_track_id: RwSignal::new(None),
            active_recording: RwSignal::new(None),
            recordings_library_refresh_tick: RwSignal::new(0),
            selected_cop_item: RwSignal::new(None),
            map_context_menu: RwSignal::new(None),
            zone_draft: RwSignal::new(None),
            hass_status: RwSignal::new(None),
            bird_entities: RwSignal::new(vec![]),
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
