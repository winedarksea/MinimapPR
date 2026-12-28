pub mod context_menu;
mod menu_place;
pub mod dock;
pub mod dock_section;
mod dock_widths;
pub mod layout;
pub mod live_map_panels;
mod map_warning_banner;
pub mod panel_switcher;
pub mod registry;
pub mod section_status;
pub mod status_ribbon;
pub mod warnings_out_of_view;
pub mod zones;
pub mod zones_pane;

use crate::inspector::SelectedItemSection;
use crate::live_status::missing_value_text;
use crate::live_status::open_alerts::{open_alert_count_memo, OpenAlertCount};
use crate::map::MapPanel;
use crate::panels::alerts::{AlertFilter, AlertsPane};
use crate::panels::heard_nearby_tray::HeardNearbyTray;
use crate::panels::node_status::health_summary::{node_health_heading, NodeHealthSummary};
use crate::panels::{
    detections::DetectionsPane, node_status::NodeStatusPanel, rf_panel::RfPanel, seismic_panel::SeismicPanel,
    speech_panel::SpeechPanel, tracks::TracksPane,
};
use crate::state::feed_health::FeedAvailability;
use crate::state::{AppState, PolledFeed};
use dock::WorkspaceDock;
use dock_section::{DockSection, HeadingTone, SectionHeading};
use dock_widths::DockWidths;
use layout::{DockSide, WorkspaceLayout};
use leptos::prelude::*;
use live_map_panels::{use_shown_live_map_panel, LiveMapPanel};
use map_warning_banner::MapWarningBanner;
use registry::DrawerId;
use status_ribbon::StatusRibbon;
use zones::editor::ZoneEditor;
use zones_pane::ZonesPane;

/// Open alerts only: the list also holds handled ones, behind its filters.
fn alerts_heading(open_alerts: &OpenAlertCount, availability: &FeedAvailability) -> SectionHeading {
    match open_alerts.total_text() {
        None => SectionHeading {
            text: missing_value_text(availability).to_string(),
            tone: HeadingTone::Neutral,
            starts_closed: true,
        },
        Some(_) if open_alerts.total == Some(0) => {
            SectionHeading { text: "None open".to_string(), tone: HeadingTone::Neutral, starts_closed: true }
        }
        Some(count) => SectionHeading { text: format!("{count} open"), tone: HeadingTone::Danger, starts_closed: false },
    }
}

#[component]
pub fn MapWorkspace() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let persisted_layout = WorkspaceLayout::load();

    let node_cards_open = RwSignal::new(persisted_layout.node_cards_open);
    let tracks_open = RwSignal::new(persisted_layout.tracks_open);
    let detections_open = RwSignal::new(persisted_layout.detections_open);
    let alerts_open = RwSignal::new(persisted_layout.alerts_open);
    let zones_open = RwSignal::new(persisted_layout.zones_open);
    let rf_open = RwSignal::new(persisted_layout.rf_open);
    let seismic_open = RwSignal::new(persisted_layout.seismic_open);
    let speech_open = RwSignal::new(persisted_layout.speech_open);
    let dock_widths = DockWidths::new(persisted_layout.left_dock_width_px, persisted_layout.right_dock_width_px);

    Effect::new(move |_| {
        WorkspaceLayout {
            node_cards_open: node_cards_open.get(),
            tracks_open: tracks_open.get(),
            detections_open: detections_open.get(),
            alerts_open: alerts_open.get(),
            zones_open: zones_open.get(),
            rf_open: rf_open.get(),
            seismic_open: seismic_open.get(),
            speech_open: speech_open.get(),
            left_dock_width_px: dock_widths.chosen(DockSide::Left),
            right_dock_width_px: dock_widths.chosen(DockSide::Right),
        }
        .save();
    });

    let shown_panel = use_shown_live_map_panel();
    shown_panel.show_map_while_drawing(state.zone_draft);
    shown_panel.open_alert_section_with_its_panel(alerts_open);

    let nodes = state.nodes;
    let node_count = Signal::derive(move || nodes.with(Vec::len));
    let node_heading = Signal::derive(move || nodes.with(|nodes| node_health_heading(nodes)));
    // Without nodes it holds one line that says so, and the section opens without the saved choice.
    let shows_node_panel = Signal::derive(move || node_cards_open.get() || nodes.with(Vec::is_empty));
    let track_count = Signal::derive(move || state.tracks.with(Vec::len));
    let detection_count = Signal::derive(move || state.detections.with(|calls| calls.len()));
    let alert_count = Signal::derive(move || state.alerts.with(|alerts| alerts.len()));
    let open_alerts = open_alert_count_memo(&state);
    let alert_availability = state.feed_health.availability(PolledFeed::Alerts);
    let alert_heading = Signal::derive(move || {
        open_alerts.with(|count| alert_availability.with(|availability| alerts_heading(count, availability)))
    });
    let alert_filter = RwSignal::new(AlertFilter::Open);
    let show_open_alerts = Callback::new(move |()| {
        alert_filter.set(AlertFilter::Open);
        alerts_open.set(true);
        shown_panel.show(LiveMapPanel::Alerts);
    });
    let zone_count = Signal::derive(move || state.zones.with(Vec::len));
    let has_node_with = move |capabilities: &'static [&'static str]| {
        Memo::new(move |_| {
            nodes.with(|nodes| {
                nodes.iter().any(|node| capabilities.iter().any(|capability| node.has_capability(capability)))
            })
        })
    };
    let has_rf_node = has_node_with(&["sdr", "radar_24g"]);
    let has_seismic_node = has_node_with(&["seismic"]);
    let rf_emitter_count = Signal::derive(move || {
        state.modality.rf_spectra.with(|frames| frames.iter().map(|frame| frame.emitters.len()).sum::<usize>())
    });
    let seismic_trace_count = Signal::derive(move || state.modality.seismic_traces.with(|traces| traces.len()));
    let speech_line_count = Signal::derive(move || state.modality.speech_lines.with(|lines| lines.len()));

    let page = NodeRef::<leptos::html::Main>::new();
    shown_panel.return_to_place_in(page);

    view! {
        <main
            class="cop-workspace"
            node_ref=page
            // Scrolling in a list inside the page does not bubble.
            on:scroll:capture=move |_| shown_panel.remember_place()
            data-live-map-panel=move || shown_panel.get().style_name()
            style=move || dock_widths.style_properties()
        >
            <div class="cop-workspace-map">
                <MapPanel />
            </div>

            <WorkspaceDock side=DockSide::Left widths=dock_widths>
                <div class="workspace-dock-sections">
                    <DockSection
                        title=DrawerId::Nodes.title()
                        icon="hub"
                        feed=PolledFeed::Nodes
                        open=node_cards_open
                        item_count=node_count
                        heading=node_heading
                        summary=|| view! { <NodeHealthSummary /> }
                    >
                        <NodeStatusPanel is_shown=shows_node_panel />
                    </DockSection>
                </div>
            </WorkspaceDock>

            // Between the docks, whatever their width: nothing here can cover a dock or be covered.
            <div class="workspace-center">
                <StatusRibbon show_open_alerts />
                <MapWarningBanner />
                <ZoneEditor />
                <HeardNearbyTray />
            </div>

            <WorkspaceDock side=DockSide::Right widths=dock_widths>
                // Above the scrolling sections: no selection or scrolling takes the open alerts away.
                <DockSection
                    title=DrawerId::Alerts.title()
                    icon="notification_important"
                    feed=PolledFeed::Alerts
                    open=alerts_open
                    item_count=alert_count
                    heading=alert_heading
                >
                    <AlertsPane active_filter=alert_filter />
                </DockSection>
                <div class="workspace-dock-sections">
                    <DockSection
                        title=DrawerId::Tracks.title()
                        icon="near_me"
                        feed=PolledFeed::Tracks
                        open=tracks_open
                        item_count=track_count
                    >
                        <TracksPane />
                    </DockSection>
                    <DockSection
                        title=DrawerId::Detections.title()
                        icon="graphic_eq"
                        feed=PolledFeed::Detections
                        open=detections_open
                        item_count=detection_count
                    >
                        <DetectionsPane />
                    </DockSection>
                    <DockSection
                        title=DrawerId::Zones.title()
                        icon="polyline"
                        feed=PolledFeed::Zones
                        open=zones_open
                        item_count=zone_count
                    >
                        <ZonesPane />
                    </DockSection>
                    <DockSection
                        title=DrawerId::Speech.title()
                        icon="record_voice_over"
                        feed=PolledFeed::Transcripts
                        open=speech_open
                        item_count=speech_line_count
                    >
                        <SpeechPanel />
                    </DockSection>
                    {move || has_rf_node.get().then(|| view! {
                        <DockSection
                            title=DrawerId::Rf.title()
                            icon="settings_input_antenna"
                            open=rf_open
                            item_count=rf_emitter_count
                        >
                            <RfPanel />
                        </DockSection>
                    })}
                    {move || has_seismic_node.get().then(|| view! {
                        <DockSection
                            title=DrawerId::Seismic.title()
                            icon="monitor_heart"
                            open=seismic_open
                            item_count=seismic_trace_count
                        >
                            <SeismicPanel />
                        </DockSection>
                    })}
                </div>
                <SelectedItemSection />
            </WorkspaceDock>

            <context_menu::MapContextMenu />
        </main>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_open_alerts_open_their_section() {
        let heading = |total: Option<usize>| {
            let count = OpenAlertCount { total, is_lower_bound: false, listed: 0, source: PolledFeed::Alerts };
            alerts_heading(&count, &FeedAvailability::Failed { reason: "HTTP 503".to_string() })
        };
        assert!(heading(Some(0)).starts_closed);
        assert_eq!(heading(Some(0)).text, "None open");
        assert!(!heading(Some(2)).starts_closed);
        assert_eq!((heading(Some(2)).text.as_str(), heading(Some(2)).tone), ("2 open", HeadingTone::Danger));
        assert_eq!(heading(None).text, "Not loaded", "handled alerts may be listed while the open ones failed");
    }
}
