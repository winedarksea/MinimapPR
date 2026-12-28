//! What became of the last save, over the form and next to the decision buttons.
//!
//! It takes no room of its own: a message in the flow would push the buttons away from the finger
//! that pressed them. Where there is room for it depends on how far the page is scrolled, which
//! styles cannot know, so its place is worked out when it appears and again on every scroll: the
//! buttons may be sticky, and the message goes with them.

use super::page_listener::listen_before_the_page;
use leptos::ev;
use leptos::html::Div;
use leptos::prelude::*;
use leptos::task::{spawn_local, tick};
use wasm_bindgen::JsCast;

const GAP_PX: f64 = 8.0;
const MESSAGE_MARGIN_PX: f64 = 4.0;

/// Upper and lower edge in the window.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Edges {
    top: f64,
    bottom: f64,
}

impl Edges {
    fn of(element: &web_sys::Element) -> Self {
        let rect = element.get_bounding_client_rect();
        Self { top: rect.top(), bottom: rect.bottom() }
    }

    fn height(self) -> f64 {
        self.bottom - self.top
    }

    fn overlaps(self, other: Self) -> bool {
        self.top < other.bottom && other.top < self.bottom
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MessagePlace {
    top: f64,
    /// What does not fit is scrolled to within the message.
    max_height: f64,
}

/// Below the buttons, else above them, else on the side with more room; never over them.
/// Buttons out of view were pressed by a key: then at the edge of the view nearest to them.
fn place_of_message(buttons: Edges, view: Edges, message_height: f64) -> MessagePlace {
    if !buttons.overlaps(view) {
        let max_height = (view.height() - 2.0 * MESSAGE_MARGIN_PX).max(0.0);
        let top = if buttons.bottom <= view.top {
            view.top + MESSAGE_MARGIN_PX
        } else {
            view.bottom - MESSAGE_MARGIN_PX - message_height.min(max_height)
        };
        return MessagePlace { top, max_height };
    }
    let room_below = view.bottom - MESSAGE_MARGIN_PX - buttons.bottom - GAP_PX;
    let room_above = buttons.top - GAP_PX - view.top - MESSAGE_MARGIN_PX;
    let is_below = message_height <= room_below || (message_height > room_above && room_below >= room_above);
    if is_below {
        MessagePlace { top: buttons.bottom + GAP_PX, max_height: room_below.max(0.0) }
    } else {
        let max_height = room_above.max(0.0);
        MessagePlace { top: buttons.top - GAP_PX - message_height.min(max_height), max_height }
    }
}

/// The part of the window that shows what is in `element`: inside everything that scrolls or cuts it.
fn view_around(element: &web_sys::Element) -> Option<Edges> {
    let window = web_sys::window()?;
    let mut view = Edges { top: 0.0, bottom: window.inner_height().ok()?.as_f64()? };
    let mut ancestor = element.parent_element();
    while let Some(outer) = ancestor {
        let overflow = window.get_computed_style(&outer).ok().flatten()?.get_property_value("overflow-y").ok()?;
        if overflow != "visible" {
            let edges = Edges::of(&outer);
            view = Edges { top: view.top.max(edges.top), bottom: view.bottom.min(edges.bottom) };
        }
        ancestor = outer.parent_element();
    }
    Some(view)
}

fn put_in_place(bar: &web_sys::HtmlElement, message: &web_sys::HtmlElement) {
    let Some(view) = view_around(bar) else { return };
    let style = message.style();
    let scrolled_px = message.scroll_top();
    let _ = style.set_property("max-height", "none");
    let bar_edges = Edges::of(bar);
    let place = place_of_message(bar_edges, view, Edges::of(message).height());
    // Within the bar, so that it goes with the buttons when the page is scrolled.
    let _ = style.set_property("top", &format!("{}px", place.top - bar_edges.top));
    let _ = style.set_property("max-height", &format!("{}px", place.max_height));
    message.set_scroll_top(scrolled_px);
}

/// Whether the focus went to something that the message lies over.
fn hides(message: &web_sys::HtmlElement, focused: &web_sys::Element) -> bool {
    let (over, under) = (message.get_bounding_client_rect(), focused.get_bounding_client_rect());
    !focused.contains(Some(message.as_ref()))
        && Edges::of(message).overlaps(Edges::of(focused))
        && over.left() < under.right()
        && under.left() < over.right()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum MessageClosed {
    /// `had_focus`: the focus was in the message and goes with it.
    ByPerson { had_focus: bool },
    /// The focus went to a field that the message lay over.
    ForFieldBelow,
}

/// `bar`: the positioned element around the decision buttons that this is shown in.
#[component]
pub(super) fn SaveOutcomeMessage(
    bar: NodeRef<Div>,
    /// Read again whenever the height of the message may have changed.
    #[prop(into)] contents_changed: Signal<()>,
    on_close: Callback<MessageClosed>,
    children: Children,
) -> impl IntoView {
    let message = NodeRef::<Div>::new();
    let place = move || {
        if let (Some(Some(bar)), Some(Some(message))) = (bar.try_get_untracked(), message.try_get_untracked()) {
            put_in_place(&bar, &message);
        }
    };
    Effect::new(move |_| {
        contents_changed.track();
        message.track();
        place();
        // The form around it takes over the newer review at the same time.
        spawn_local(async move {
            tick().await;
            place();
        });
    });
    let on_resize = window_event_listener(ev::resize, move |_| place());
    on_cleanup(move || on_resize.remove());
    let parts = move || Some((bar.try_get_untracked()??, message.try_get_untracked()??));
    let close = move || {
        let has_focus = parts().is_some_and(|(_, message)| message.contains(document().active_element().as_deref()));
        on_close.run(MessageClosed::ByPerson { had_focus: has_focus });
    };
    listen_before_the_page("scroll", move |event| {
        let Some((bar, message)) = parts() else { return };
        let scrolled = event.target().and_then(|target| target.dyn_into::<web_sys::Node>().ok());
        let is_the_message = message.contains(scrolled.as_ref());
        // Buttons scrolled out of view take the message with them; it was read there.
        if !is_the_message && view_around(&bar).is_some_and(|view| view.overlaps(Edges::of(&bar))) {
            put_in_place(&bar, &message);
        }
    });
    listen_before_the_page("keydown", move |event| {
        let is_escape = event
            .dyn_ref::<web_sys::KeyboardEvent>()
            .is_some_and(|event| event.key() == "Escape" && !event.is_composing());
        if is_escape {
            // The drawer around the form would close as well.
            event.stop_propagation();
            close();
        }
    });
    listen_before_the_page("focusin", move |event| {
        let Some((bar, message)) = parts() else { return };
        let Some(focused) = event.target().and_then(|target| target.dyn_into::<web_sys::Element>().ok()) else { return };
        if !bar.contains(Some(focused.as_ref())) && hides(&message, &focused) {
            on_close.run(MessageClosed::ForFieldBelow);
        }
    });

    view! {
        <div class="review-save-message" node_ref=message>
            {children()}
            <button type="button" class="btn-sm" on:click=move |_| close()>"Close message"</button>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEW: Edges = Edges { top: 50.0, bottom: 550.0 };

    fn place(buttons_top: f64, buttons_bottom: f64, message_height: f64) -> MessagePlace {
        place_of_message(Edges { top: buttons_top, bottom: buttons_bottom }, VIEW, message_height)
    }

    #[test]
    fn the_message_is_in_view_and_never_over_the_buttons() {
        assert_eq!(place(200.0, 230.0, 100.0).top, 238.0, "below, where there is room");
        assert_eq!(place(500.0, 530.0, 100.0).top, 392.0, "above, at the lower edge");
        // No room for all of it on either side: the larger one, scrolled within.
        assert_eq!(place(200.0, 230.0, 400.0), MessagePlace { top: 238.0, max_height: 308.0 });
        assert_eq!(place(400.0, 430.0, 400.0), MessagePlace { top: 54.0, max_height: 338.0 });
    }

    #[test]
    fn buttons_out_of_view_leave_the_message_at_their_edge() {
        assert_eq!(place(700.0, 730.0, 100.0).top, 446.0);
        assert_eq!(place(-100.0, -70.0, 100.0).top, 54.0);
        assert_eq!(place(700.0, 730.0, 900.0), MessagePlace { top: 54.0, max_height: 492.0 });
    }
}
