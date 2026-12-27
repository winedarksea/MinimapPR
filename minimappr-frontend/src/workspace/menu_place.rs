//! Keeps the menu of a map point clear of what lies over the bottom of every page: moving cameras
//! with their Stop, and the player. Both can appear or grow while the menu is open.

use leptos::html::Div;
use leptos::prelude::*;
use wasm_bindgen::prelude::Closure;
use wasm_bindgen::JsCast;

const STRIPS_SELECTOR: &str = ".page-strips";
const GAP_PX: f64 = 8.0;

/// Vertical extent on the screen.
#[derive(Clone, Copy)]
struct Extent {
    top: f64,
    bottom: f64,
}

/// How far the menu moves up from its map point. Its top, with Close, stays in the map area.
fn lift_px(menu: Extent, lowest_bottom: f64, area_top: f64) -> f64 {
    (menu.bottom - lowest_bottom).min(menu.top - area_top - GAP_PX).max(0.0)
}

fn measured_lift_px(menu: &web_sys::HtmlElement, current_lift_px: f64) -> Option<f64> {
    let window = web_sys::window()?;
    let menu_box = menu.get_bounding_client_rect();
    let area_top = menu.offset_parent()?.get_bounding_client_rect().top().max(0.0);
    let mut lowest_bottom = window.inner_height().ok()?.as_f64()? - GAP_PX;
    if let Some(strips) = window.document()?.query_selector(STRIPS_SELECTOR).ok().flatten() {
        let strips_box = strips.get_bounding_client_rect();
        let is_above = strips_box.left() < menu_box.right() && menu_box.left() < strips_box.right();
        if strips_box.height() > 0.0 && is_above {
            lowest_bottom = lowest_bottom.min(strips_box.top() - GAP_PX);
        }
    }
    let unlifted = Extent { top: menu_box.top() + current_lift_px, bottom: menu_box.bottom() + current_lift_px };
    Some(lift_px(unlifted, lowest_bottom, area_top))
}

struct SizeWatch {
    observer: web_sys::ResizeObserver,
    _on_resize: Closure<dyn FnMut()>,
}

impl Drop for SizeWatch {
    fn drop(&mut self) {
        self.observer.disconnect();
    }
}

/// Pixels by which the menu has to be drawn higher than its map point.
pub(super) fn lift_above_strips(menu: NodeRef<Div>) -> ReadSignal<f64> {
    let (lift, set_lift) = signal(0.0_f64);
    // The menu is drawn anew when the cameras change, so its element does as well.
    Effect::new(move |_: Option<Option<SizeWatch>>| {
        let menu = menu.get()?;
        let measured = menu.clone();
        let on_resize = Closure::<dyn FnMut()>::new(move || {
            let current = lift.try_get_untracked().unwrap_or_default();
            if let Some(needed) = measured_lift_px(&measured, current).filter(|needed| (needed - current).abs() >= 1.0) {
                set_lift.try_set(needed);
            }
        });
        let observer = web_sys::ResizeObserver::new(on_resize.as_ref().unchecked_ref()).ok()?;
        // Reports the first size too, before the menu is painted.
        observer.observe(&menu);
        if let Some(strips) = document().query_selector(STRIPS_SELECTOR).ok().flatten() {
            observer.observe(&strips);
        }
        Some(SizeWatch { observer, _on_resize: on_resize })
    });
    lift
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_menu_moves_up_only_as_far_as_needed_and_keeps_its_top() {
        let menu = Extent { top: 300.0, bottom: 600.0 };
        assert_eq!(lift_px(menu, 700.0, 48.0), 0.0);
        assert_eq!(lift_px(menu, 500.0, 48.0), 100.0);
        assert_eq!(lift_px(menu, 200.0, 48.0), 244.0);
        assert_eq!(lift_px(Extent { top: 50.0, bottom: 600.0 }, 500.0, 48.0), 0.0);
    }
}
