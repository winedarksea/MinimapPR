//! The width each dock is shown with: the chosen one, less what the window lacks.
//! The choice is kept, so that a wider window shows it again.

use super::layout::{DockSide, MAX_DOCK_WIDTH_PX, MIN_CENTER_WIDTH_PX, MIN_DOCK_WIDTH_PX};
use leptos::ev;
use leptos::prelude::*;

/// Beside and between the docks: four times the widest `--mmp-density-gap-md`.
const DOCK_MARGINS_PX: f64 = 48.0;
/// Up to this width the centre lies above the docks (`workspace-docks.css`). A narrower window
/// is a phone and shows one panel instead (`phone*.css`); the choices then wait for a wider one.
const CENTER_ABOVE_DOCKS_MAX_WINDOW_PX: f64 = 820.0;
const DOCK_MARGINS_BELOW_CENTER_PX: f64 = 32.0;

/// The most a dock can be shown with beside the other one. Two docks that are both too
/// wide get half of the room each; one that needs less leaves the rest to the other.
fn widest_shown_px(other_chosen_px: f64, window_px: f64) -> f64 {
    let reserved_px = if window_px > CENTER_ABOVE_DOCKS_MAX_WINDOW_PX {
        MIN_CENTER_WIDTH_PX + DOCK_MARGINS_PX
    } else {
        DOCK_MARGINS_BELOW_CENTER_PX
    };
    let room_px = window_px - reserved_px;
    // Whole pixels, rounded down: rounding up would take from the centre.
    (room_px / 2.0).max(room_px - other_chosen_px).clamp(0.0, MAX_DOCK_WIDTH_PX).floor()
}

/// What to keep as the choice when the reader makes the dock `wanted_px` wide.
fn choice_for(wanted_px: f64, earlier_choice_px: f64, widest_px: f64) -> f64 {
    if wanted_px >= widest_px {
        // The window stops it here, not the reader: a wider earlier choice stands.
        earlier_choice_px.max(widest_px)
    } else {
        wanted_px
    }
    .clamp(MIN_DOCK_WIDTH_PX, MAX_DOCK_WIDTH_PX)
}

fn window_width_px() -> f64 {
    window().inner_width().ok().and_then(|width| width.as_f64()).expect("a window has a width")
}

#[derive(Clone, Copy)]
pub struct DockWidths {
    left_chosen_px: RwSignal<f64>,
    right_chosen_px: RwSignal<f64>,
    window_px: RwSignal<f64>,
}

impl DockWidths {
    /// Follows the window until the owner is cleaned up.
    pub fn new(left_chosen_px: f64, right_chosen_px: f64) -> Self {
        let window_px = RwSignal::new(window_width_px());
        let resize_listener = window_event_listener(ev::resize, move |_| window_px.set(window_width_px()));
        on_cleanup(move || resize_listener.remove());
        Self {
            left_chosen_px: RwSignal::new(DockSide::Left.clamp_width(left_chosen_px)),
            right_chosen_px: RwSignal::new(DockSide::Right.clamp_width(right_chosen_px)),
            window_px,
        }
    }

    fn choice(&self, side: DockSide) -> RwSignal<f64> {
        match side {
            DockSide::Left => self.left_chosen_px,
            DockSide::Right => self.right_chosen_px,
        }
    }

    pub fn chosen(&self, side: DockSide) -> f64 {
        self.choice(side).get()
    }

    pub fn widest_shown(&self, side: DockSide) -> f64 {
        widest_shown_px(self.choice(side.opposite()).get(), self.window_px.get())
    }

    /// Below the smallest choice only where the window leaves no room for it.
    pub fn narrowest_shown(&self, side: DockSide) -> f64 {
        MIN_DOCK_WIDTH_PX.min(self.widest_shown(side))
    }

    pub fn shown(&self, side: DockSide) -> f64 {
        self.chosen(side).min(self.widest_shown(side))
    }

    pub fn choose(&self, side: DockSide, wanted_px: f64, earlier_choice_px: f64) {
        let widest_px = untrack(|| self.widest_shown(side));
        self.choice(side).set(choice_for(wanted_px, earlier_choice_px, widest_px));
    }

    /// For the element that holds both docks: what lies between them needs the widths too.
    pub fn style_properties(&self) -> String {
        format!(
            "--left-dock-width: {:.0}px; --right-dock-width: {:.0}px;",
            self.shown(DockSide::Left),
            self.shown(DockSide::Right)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shown(left_px: f64, right_px: f64, window_px: f64) -> (f64, f64) {
        (left_px.min(widest_shown_px(right_px, window_px)), right_px.min(widest_shown_px(left_px, window_px)))
    }

    #[test]
    fn the_center_keeps_its_width_beside_the_widest_docks() {
        for window_px in [821.0, 900.0, 1024.0, 1181.0, 1300.0, 1920.0] {
            let (left_px, right_px) = shown(MAX_DOCK_WIDTH_PX, MAX_DOCK_WIDTH_PX, window_px);
            assert_eq!(left_px, right_px);
            assert!(window_px - left_px - right_px - DOCK_MARGINS_PX >= MIN_CENTER_WIDTH_PX, "{window_px}");
        }
        assert_eq!(shown(520.0, 520.0, 1920.0), (520.0, 520.0));
    }

    #[test]
    fn the_phone_styles_begin_right_below_the_narrowest_window_with_docks() {
        let phone_limit = format!("(max-width: {}px)", CENTER_ABOVE_DOCKS_MAX_WINDOW_PX - 0.02);
        for styles in [
            include_str!("../../styles/phone.css"),
            include_str!("../../styles/phone-live-map.css"),
            include_str!("../../styles/phone-pages.css"),
        ] {
            let conditions: Vec<&str> = styles.lines().filter(|line| line.starts_with("@media")).collect();
            assert!(!conditions.is_empty());
            assert!(conditions.iter().all(|condition| condition.contains(&phone_limit)), "{conditions:?}");
        }
    }

    #[test]
    fn a_narrow_dock_leaves_its_share_to_the_other() {
        assert_eq!(shown(300.0, 380.0, 1024.0), (300.0, 380.0), "the default widths fit");
        assert_eq!(shown(280.0, 520.0, 1024.0), (280.0, 416.0));
    }

    #[test]
    fn a_choice_wider_than_the_window_allows_is_kept_until_the_dock_is_made_narrower() {
        assert_eq!(choice_for(368.0, 520.0, 348.0), 520.0);
        assert_eq!(choice_for(328.0, 520.0, 348.0), 328.0);
        assert_eq!(choice_for(340.0, 320.0, 520.0), 340.0);
        assert_eq!(choice_for(100.0, 320.0, 520.0), MIN_DOCK_WIDTH_PX);
    }
}
