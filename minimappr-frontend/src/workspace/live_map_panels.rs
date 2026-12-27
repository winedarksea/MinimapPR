//! The panels of the live map page. A phone shows one at a time, chosen in the switcher; a wider
//! window shows them all, and the choice then has no effect. Every panel stays in the page, so a
//! change of panel or of window size loses nothing: the styles only hide the others (`phone-live-map.css`).

use crate::pages::analysis::keyboard_place::wait_until_in_document;
use crate::state::AppState;
use crate::workspace::warnings_out_of_view::provide_warnings_out_of_view;
use crate::workspace::zones::draft::ZoneDraft;
use leptos::prelude::*;
use leptos::task::{spawn_local, tick};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LiveMapPanel {
    #[default]
    Map,
    BirdsAndCalls,
    Alerts,
    Nodes,
}

impl LiveMapPanel {
    pub const ALL: [Self; 4] = [Self::Map, Self::BirdsAndCalls, Self::Alerts, Self::Nodes];

    /// The value of `data-live-map-panel` that the styles select by.
    pub fn style_name(self) -> &'static str {
        match self {
            Self::Map => "map",
            Self::BirdsAndCalls => "birds-and-calls",
            Self::Alerts => "alerts",
            Self::Nodes => "nodes",
        }
    }

    /// Its list, which scrolls in itself where the window is high enough.
    fn list_selector(self) -> Option<&'static str> {
        match self {
            Self::Map => None,
            Self::BirdsAndCalls => Some(".workspace-dock-right > .workspace-dock-sections"),
            Self::Alerts => Some(".workspace-dock-right > .workspace-drawer .workspace-drawer-body"),
            Self::Nodes => Some(".workspace-dock-left > .workspace-dock-sections"),
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Map => "Map",
            Self::BirdsAndCalls => "Birds & calls",
            Self::Alerts => "Alerts",
            Self::Nodes => "Nodes",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Self::Map => "map",
            Self::BirdsAndCalls => "graphic_eq",
            Self::Alerts => "notification_important",
            Self::Nodes => "hub",
        }
    }
}

/// How far a panel is scrolled: the page as one in a low window, else the list in it.
#[derive(Clone, Copy, Default)]
struct ScrollPlace {
    page_px: i32,
    list_px: i32,
}

/// The panel in view. It belongs to the app, not to the page: links on other pages choose it too.
#[derive(Clone, Copy)]
pub struct ShownLiveMapPanel {
    panel: RwSignal<LiveMapPanel>,
    places: StoredValue<[ScrollPlace; LiveMapPanel::ALL.len()]>,
}

pub fn provide_shown_live_map_panel() {
    provide_context(ShownLiveMapPanel {
        panel: RwSignal::new(LiveMapPanel::default()),
        places: StoredValue::new(Default::default()),
    });
    provide_warnings_out_of_view();
}

pub fn use_shown_live_map_panel() -> ShownLiveMapPanel {
    use_context::<ShownLiveMapPanel>().expect("ShownLiveMapPanel")
}

fn live_map_page() -> Option<web_sys::Element> {
    document().query_selector(".cop-workspace").ok().flatten()
}

fn list_in(page: &web_sys::Element, panel: LiveMapPanel) -> Option<web_sys::Element> {
    page.query_selector(panel.list_selector()?).ok().flatten()
}

/// `(panel to show now, panel to return to when the drawing ends)`.
fn panels_around_drawing(
    shown: LiveMapPanel,
    return_to: Option<LiveMapPanel>,
    is_drawing: bool,
) -> (LiveMapPanel, Option<LiveMapPanel>) {
    match (is_drawing, return_to) {
        (true, None) => (LiveMapPanel::Map, Some(shown)),
        // Somebody who looked at another panel meanwhile stays there.
        (false, Some(return_to)) if shown == LiveMapPanel::Map => (return_to, None),
        (false, _) => (shown, None),
        (true, Some(_)) => (shown, return_to),
    }
}

impl ShownLiveMapPanel {
    pub fn get(self) -> LiveMapPanel {
        self.panel.get()
    }

    pub fn show(self, panel: LiveMapPanel) {
        let shown_before = self.panel.get_untracked();
        if shown_before == panel {
            return;
        }
        self.remember_place();
        self.panel.set(panel);
        // As soon as the page has the new panel, not in the next frame: on a slow screen the reader
        // may have scrolled by then, and would be taken back.
        spawn_local(async move {
            tick().await;
            self.return_to_place();
        });
    }

    pub fn remember_place(self) {
        let panel = self.panel.get_untracked();
        let Some(page) = live_map_page() else { return };
        let list_px = list_in(&page, panel).map_or(0, |list| list.scroll_top());
        self.places.update_value(|places| places[panel as usize] = ScrollPlace { page_px: page.scroll_top(), list_px });
    }

    fn return_to_place(self) {
        let panel = self.panel.get_untracked();
        let Some(page) = live_map_page() else { return };
        let place = self.places.with_value(|places| places[panel as usize]);
        page.set_scroll_top(place.page_px);
        if let Some(list) = list_in(&page, panel) {
            list.set_scroll_top(place.list_px);
        }
    }

    /// `page`: the live map page, built anew after a visit to another page.
    pub fn return_to_place_in(self, page: NodeRef<leptos::html::Main>) {
        let while_page_is_open = StoredValue::new(()); // Goes with the page.
        Effect::new(move |_| {
            let Some(page) = page.get() else { return };
            spawn_local(async move {
                if wait_until_in_document(&page, || while_page_is_open.try_get_value().is_none()).await {
                    self.return_to_place();
                }
            });
        });
    }

    /// An outline is drawn on the map; afterwards the zone's list is back.
    pub fn show_map_while_drawing(self, draft: RwSignal<Option<ZoneDraft>>) {
        let is_drawing = Memo::new(move |_| draft.with(Option::is_some));
        Effect::new(move |return_to: Option<Option<LiveMapPanel>>| {
            let (panel, return_to) =
                panels_around_drawing(self.panel.get_untracked(), return_to.flatten(), is_drawing.get());
            self.show(panel);
            return_to
        });
    }

    /// Whoever asks for the alerts wants to see them, also when their section was closed.
    pub fn open_alert_section_with_its_panel(self, alerts_open: RwSignal<bool>) {
        Effect::new(move |_| {
            if self.get() == LiveMapPanel::Alerts {
                alerts_open.set(true);
            }
        });
    }
}

/// Closes what lies over the panels, so that the chosen one is in view.
pub fn choose_live_map_panel(state: &AppState, shown: ShownLiveMapPanel, panel: LiveMapPanel) {
    state.audio_drawer_open.set(false);
    shown.show(panel);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawing_shows_the_map_and_then_the_panel_it_was_started_from() {
        let (shown, return_to) = panels_around_drawing(LiveMapPanel::BirdsAndCalls, None, true);
        assert_eq!((shown, return_to), (LiveMapPanel::Map, Some(LiveMapPanel::BirdsAndCalls)));
        assert_eq!(panels_around_drawing(shown, return_to, false), (LiveMapPanel::BirdsAndCalls, None));
    }

    #[test]
    fn a_panel_chosen_while_drawing_stays() {
        let return_to = Some(LiveMapPanel::BirdsAndCalls);
        assert_eq!(panels_around_drawing(LiveMapPanel::Alerts, return_to, true), (LiveMapPanel::Alerts, return_to));
        assert_eq!(panels_around_drawing(LiveMapPanel::Alerts, return_to, false), (LiveMapPanel::Alerts, None));
    }

    #[test]
    fn each_panel_has_its_own_name_in_the_styles() {
        const STYLES: &str = include_str!("../../styles/phone-live-map.css");
        for panel in LiveMapPanel::ALL {
            let selector = format!("[data-live-map-panel=\"{}\"]", panel.style_name());
            assert!(STYLES.contains(&selector), "{selector}");
        }
    }
}
