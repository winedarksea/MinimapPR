//! A side dock and the separator that changes its width.

use super::dock_widths::DockWidths;
use super::layout::{DockSide, MAX_DOCK_WIDTH_PX, MIN_DOCK_WIDTH_PX};
use leptos::prelude::*;
use wasm_bindgen::JsCast;

const KEYBOARD_RESIZE_STEP_PX: f64 = 20.0;

/// Not limited yet: what fits depends on the window and the other dock.
fn width_after_moving_separator(side: DockSide, width_px: f64, moved_right_px: f64) -> f64 {
    match side {
        DockSide::Left => width_px + moved_right_px,
        DockSide::Right => width_px - moved_right_px,
    }
}

/// Arrows move the separator the way they point; `None` for any other key.
fn width_after_key(side: DockSide, width_px: f64, key: &str) -> Option<f64> {
    match key {
        "ArrowLeft" => Some(width_after_moving_separator(side, width_px, -KEYBOARD_RESIZE_STEP_PX)),
        "ArrowRight" => Some(width_after_moving_separator(side, width_px, KEYBOARD_RESIZE_STEP_PX)),
        "Home" => Some(MIN_DOCK_WIDTH_PX),
        "End" => Some(MAX_DOCK_WIDTH_PX),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct SeparatorDrag {
    pointer_id: i32,
    start_x: f64,
    start_width_px: f64,
    start_choice_px: f64,
}

/// Focusable, for the arrow keys; pointer events cover mouse, pen and touch.
#[component]
fn DockSeparator(side: DockSide, widths: DockWidths) -> impl IntoView {
    let drag = StoredValue::new(None::<SeparatorDrag>);
    let start_drag = move |event: web_sys::PointerEvent| {
        if !event.is_primary() || event.button() != 0 {
            return;
        }
        // Captured, the pointer keeps reporting here when it leaves the thin separator.
        let captured = event
            .current_target()
            .and_then(|target| target.dyn_into::<web_sys::Element>().ok())
            .is_some_and(|separator| separator.set_pointer_capture(event.pointer_id()).is_ok());
        if captured {
            drag.set_value(Some(SeparatorDrag {
                pointer_id: event.pointer_id(),
                start_x: event.client_x() as f64,
                start_width_px: untrack(|| widths.shown(side)),
                start_choice_px: untrack(|| widths.chosen(side)),
            }));
        }
    };
    let move_separator = move |event: web_sys::PointerEvent| {
        if let Some(drag) = drag.get_value().filter(|drag| drag.pointer_id == event.pointer_id()) {
            let moved_right_px = event.client_x() as f64 - drag.start_x;
            let wanted_px = width_after_moving_separator(side, drag.start_width_px, moved_right_px);
            widths.choose(side, wanted_px, drag.start_choice_px);
        }
    };
    let end_drag = move |_: web_sys::PointerEvent| drag.set_value(None);
    let resize_by_key = move |event: web_sys::KeyboardEvent| {
        let (shown_px, choice_px) = untrack(|| (widths.shown(side), widths.chosen(side)));
        if let Some(wanted_px) = width_after_key(side, shown_px, &event.key()) {
            event.prevent_default();
            widths.choose(side, wanted_px, choice_px);
        }
    };

    view! {
        <div
            class="workspace-dock-resize"
            role="separator"
            tabindex="0"
            aria-orientation="vertical"
            aria-label=format!("Resize {} dock", side.name())
            aria-valuemin=move || format!("{:.0}", widths.narrowest_shown(side))
            aria-valuemax=move || format!("{:.0}", widths.widest_shown(side))
            aria-valuenow=move || format!("{:.0}", widths.shown(side))
            aria-valuetext=move || format!("{:.0} pixels wide", widths.shown(side))
            on:pointerdown=start_drag
            on:pointermove=move_separator
            on:pointerup=end_drag
            on:pointercancel=end_drag
            on:lostpointercapture=end_drag
            on:keydown=resize_by_key
        ></div>
    }
}

/// Its width comes from the custom properties of `DockWidths::style_properties`.
#[component]
pub fn WorkspaceDock(side: DockSide, widths: DockWidths, children: Children) -> impl IntoView {
    view! {
        <aside class=format!("workspace-dock workspace-dock-{}", side.name())>
            <DockSeparator side widths />
            {children()}
        </aside>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_separator_follows_the_arrow() {
        assert_eq!(width_after_key(DockSide::Left, 300.0, "ArrowRight"), Some(320.0));
        assert_eq!(width_after_key(DockSide::Right, 300.0, "ArrowRight"), Some(280.0));
        assert_eq!(width_after_key(DockSide::Right, 300.0, "ArrowLeft"), Some(320.0));
        assert_eq!(width_after_key(DockSide::Left, 300.0, "Tab"), None);
    }
}
