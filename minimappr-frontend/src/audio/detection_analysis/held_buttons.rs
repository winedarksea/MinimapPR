//! Keeps the decision buttons under the finger from the first press until a save succeeds: what is
//! above them keeps its height, and a new notice goes into the message or below the buttons.

use leptos::ev;
use leptos::html::Div;
use leptos::prelude::*;
use leptos::task::{spawn_local, tick};

#[derive(Clone, Copy)]
pub(super) struct HeldButtons {
    pub(super) above: NodeRef<Div>,
    pub(super) below: NodeRef<Div>,
    height_above_px: RwSignal<Option<f64>>,
    height_below_px: RwSignal<Option<f64>>,
    /// Whether each notice is another than at the first press. One that is not stays above.
    pub(super) has_new_decision: Memo<bool>,
    pub(super) has_new_clash: Memo<bool>,
    hold: Callback<()>,
    release: Callback<()>,
}

fn window_width_px() -> Option<f64> {
    window().inner_width().ok()?.as_f64()
}

fn height_px(element: NodeRef<Div>) -> Option<f64> {
    element.get_untracked().map(|element| element.get_bounding_client_rect().height())
}

fn as_style(height_px: Option<f64>) -> Option<String> {
    height_px.map(|height| format!("{height}px"))
}

impl HeldButtons {
    /// What the two notices above the buttons are made of.
    pub(super) fn new<Decision, Clash>(decision: Memo<Decision>, clash: Memo<Clash>) -> Self
    where
        Decision: Clone + PartialEq + Send + Sync + 'static,
        Clash: Clone + PartialEq + Send + Sync + 'static,
    {
        let (above, below) = (NodeRef::new(), NodeRef::new());
        let (height_above_px, height_below_px) = (RwSignal::new(None), RwSignal::new(None));
        let when_pressed = RwSignal::new(None::<(Decision, Clash)>);
        // Lines break elsewhere in another width; then the old heights mean nothing.
        let width_px = StoredValue::new(window_width_px());
        let on_resize = window_event_listener(ev::resize, move |_| {
            let width_now_px = window_width_px();
            if width_px.get_value() != width_now_px {
                width_px.set_value(width_now_px);
                height_above_px.set(None);
                height_below_px.set(None);
            }
        });
        on_cleanup(move || on_resize.remove());
        Self {
            above,
            below,
            height_above_px,
            height_below_px,
            has_new_decision: Memo::new(move |_| {
                when_pressed.with(|pressed| pressed.as_ref().is_some_and(|(pressed, _)| *pressed != decision.get()))
            }),
            has_new_clash: Memo::new(move |_| {
                when_pressed.with(|pressed| pressed.as_ref().is_some_and(|(_, pressed)| *pressed != clash.get()))
            }),
            hold: Callback::new(move |()| {
                if when_pressed.with_untracked(Option::is_none) {
                    height_above_px.set(height_px(above));
                    when_pressed.set(Some((decision.get_untracked(), clash.get_untracked())));
                }
                // A shorter end of a page scrolled to its end would move all of it.
                height_below_px.set(height_px(below));
            }),
            release: Callback::new(move |()| {
                when_pressed.set(None);
                height_above_px.set(None);
                height_below_px.set(None);
            }),
        }
    }

    pub(super) fn hold(self) {
        self.hold.run(());
    }

    pub(super) fn release(self) {
        self.release.run(());
    }

    /// Once the page has the notice there; no further than needed.
    pub(super) fn show_decision_below(self) {
        spawn_local(async move {
            tick().await;
            let Some(below) = self.below.try_get_untracked().flatten() else { return };
            if let Ok(Some(notice)) = below.query_selector(".review-decision-notice") {
                let nearest = web_sys::ScrollIntoViewOptions::new();
                nearest.set_block(web_sys::ScrollLogicalPosition::Nearest);
                notice.scroll_into_view_with_scroll_into_view_options(&nearest);
            }
        });
    }

    pub(super) fn least_height_above(self) -> Option<String> {
        as_style(self.height_above_px.get())
    }

    pub(super) fn least_height_below(self) -> Option<String> {
        as_style(self.height_below_px.get())
    }
}
