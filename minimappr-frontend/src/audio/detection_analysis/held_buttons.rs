//! Keeps the decision buttons under the finger from the first press until a save succeeds: what is
//! above them keeps its height, and a new notice goes into the message or below the buttons.

use leptos::html::Div;
use leptos::prelude::*;

#[derive(Clone, Copy)]
pub(super) struct HeldButtons {
    pub(super) above: NodeRef<Div>,
    pub(super) below: NodeRef<Div>,
    height_above_px: RwSignal<Option<f64>>,
    height_below_px: RwSignal<Option<f64>>,
    /// Whether the notices are others than at the first press.
    pub(super) has_new_notices: Memo<bool>,
    hold: Callback<()>,
    release: Callback<()>,
}

fn height_px(element: NodeRef<Div>) -> Option<f64> {
    element.get_untracked().map(|element| element.get_bounding_client_rect().height())
}

fn as_style(height_px: Option<f64>) -> Option<String> {
    height_px.map(|height| format!("{height}px"))
}

impl HeldButtons {
    /// `notices`: all that decides what is told above the buttons.
    pub(super) fn new<T: Clone + PartialEq + Send + Sync + 'static>(notices: Memo<T>) -> Self {
        let (above, below) = (NodeRef::new(), NodeRef::new());
        let (height_above_px, height_below_px) = (RwSignal::new(None), RwSignal::new(None));
        let notices_when_pressed = RwSignal::new(None::<T>);
        Self {
            above,
            below,
            height_above_px,
            height_below_px,
            has_new_notices: Memo::new(move |_| {
                notices_when_pressed.with(|pressed| pressed.as_ref().is_some_and(|pressed| *pressed != notices.get()))
            }),
            hold: Callback::new(move |()| {
                if notices_when_pressed.with_untracked(Option::is_none) {
                    height_above_px.set(height_px(above));
                    notices_when_pressed.set(Some(notices.get_untracked()));
                }
                // A shorter end of a page scrolled to its end would move all of it.
                height_below_px.set(height_px(below));
            }),
            release: Callback::new(move |()| {
                notices_when_pressed.set(None);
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

    pub(super) fn height_above(self) -> Option<String> {
        as_style(self.height_above_px.get())
    }

    pub(super) fn least_height_below(self) -> Option<String> {
        as_style(self.height_below_px.get())
    }
}
