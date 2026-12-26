pub mod context_menu;
pub mod dock;
pub mod layout;
pub mod registry;
pub mod status_ribbon;
pub mod zones_pane;

use crate::components::drawer_shell::DrawerShell;
use crate::inspector::EntityInspector;
use crate::map::MapPanel;
use crate::panels::{
    alerts::AlertsPane, detections::DetectionsPane, node_status::NodeStatusPanel,
    rf_panel::RfPanel, seismic_panel::SeismicPanel, speech_panel::SpeechPanel, tracks::TracksPane,
};
use crate::state::AppState;
use layout::{clamp_dock_width, WorkspaceLayout};
use leptos::prelude::*;
use registry::DrawerId;
use zones_pane::ZonesPane;

#[component]
pub fn MapWorkspace() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let persisted_layout = WorkspaceLayout::load();

    let nodes_open = RwSignal::new(persisted_layout.nodes_open);
    let tracks_open = RwSignal::new(persisted_layout.tracks_open);
    let detections_open = RwSignal::new(persisted_layout.detections_open);
    let alerts_open = RwSignal::new(persisted_layout.alerts_open);
    let zones_open = RwSignal::new(persisted_layout.zones_open);
    let rf_open = RwSignal::new(persisted_layout.rf_open);
    let seismic_open = RwSignal::new(persisted_layout.seismic_open);
    let speech_open = RwSignal::new(persisted_layout.speech_open);
    let left_dock_width_px = RwSignal::new(clamp_dock_width(persisted_layout.left_dock_width_px));
    let right_dock_width_px = RwSignal::new(clamp_dock_width(persisted_layout.right_dock_width_px));

    Effect::new(move |_| {
        WorkspaceLayout {
            nodes_open: nodes_open.get(),
            tracks_open: tracks_open.get(),
            detections_open: detections_open.get(),
            alerts_open: alerts_open.get(),
            zones_open: zones_open.get(),
            rf_open: rf_open.get(),
            seismic_open: seismic_open.get(),
            speech_open: speech_open.get(),
            left_dock_width_px: left_dock_width_px.get(),
            right_dock_width_px: right_dock_width_px.get(),
        }
        .save();
    });

    let node_count = Signal::derive(move || state.nodes.get().len());
    let track_count = Signal::derive(move || state.tracks.get().len());
    let detection_count = Signal::derive(move || state.detections.get().len());
    let alert_count = Signal::derive(move || state.alerts.get().len());
    let zone_count = Signal::derive(move || state.zones.get().len());
    let rf_node_count = Signal::derive(move || {
        state
            .nodes
            .get()
            .into_iter()
            .filter(|node| node.has_capability("sdr") || node.has_capability("radar_24g"))
            .count()
    });
    let seismic_node_count = Signal::derive(move || {
        state
            .nodes
            .get()
            .into_iter()
            .filter(|node| node.has_capability("seismic"))
            .count()
    });
    let rf_badge_count = Signal::derive(move || {
        state
            .modality
            .rf_spectra
            .get()
            .into_iter()
            .map(|frame| frame.emitters.len())
            .sum::<usize>()
    });
    let seismic_badge_count = Signal::derive(move || state.modality.seismic_traces.get().len());
    let speech_badge_count = Signal::derive(move || state.modality.speech_lines.get().len());

    view! {
        <main class="cop-workspace">
            <div class="cop-workspace-map">
                <MapPanel />
                <crate::panels::heard_nearby_tray::HeardNearbyTray />
            </div>

            <status_ribbon::StatusRibbon />

            <dock::WorkspaceDock side="left" width_px=left_dock_width_px>
                <DrawerShell title=DrawerId::Nodes.title() icon="hub" open=nodes_open badge=node_count>
                    <NodeStatusPanel />
                </DrawerShell>
            </dock::WorkspaceDock>

            <dock::WorkspaceDock side="right" width_px=right_dock_width_px>
                <DrawerShell title=DrawerId::Tracks.title() icon="near_me" open=tracks_open badge=track_count>
                    <TracksPane />
                </DrawerShell>
                <DrawerShell title=DrawerId::Detections.title() icon="graphic_eq" open=detections_open badge=detection_count>
                    <DetectionsPane />
                </DrawerShell>
                <DrawerShell title=DrawerId::Alerts.title() icon="notification_important" open=alerts_open badge=alert_count>
                    <AlertsPane />
                </DrawerShell>
                <DrawerShell title=DrawerId::Zones.title() icon="polyline" open=zones_open badge=zone_count>
                    <ZonesPane />
                </DrawerShell>
                <DrawerShell title=DrawerId::Speech.title() icon="record_voice_over" open=speech_open badge=speech_badge_count>
                    <SpeechPanel />
                </DrawerShell>
                {move || (rf_node_count.get() > 0).then(|| view! {
                    <DrawerShell title=DrawerId::Rf.title() icon="settings_input_antenna" open=rf_open badge=rf_badge_count>
                        <RfPanel />
                    </DrawerShell>
                })}
                {move || (seismic_node_count.get() > 0).then(|| view! {
                    <DrawerShell title=DrawerId::Seismic.title() icon="monitor_heart" open=seismic_open badge=seismic_badge_count>
                        <SeismicPanel />
                    </DrawerShell>
                })}
            </dock::WorkspaceDock>

            <EntityInspector right_dock_width_px />
            <context_menu::MapContextMenu />
            <context_menu::ZoneDraftDialog />
        </main>
    }
}
