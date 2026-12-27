//! Which windows are phones: those narrower than the docks need, and phones held on their side,
//! which are wider but low. The styles use the same condition (`phone*.css`, compared below).

use leptos::prelude::window;

/// The second part ends below 1024 px: a tablet with its keyboard open is as low, and a change of
/// layout would hide the field that is typed in.
pub const PHONE_WINDOW: &str = "(max-width: 819.98px), (max-width: 1023.98px) and (max-height: 500px) and (pointer: coarse)";

/// On its side, or with the keyboard open: there the live map page scrolls as one.
const LOW_PHONE_WINDOW: &str =
    "(max-width: 819.98px) and (max-height: 560px), (max-width: 1023.98px) and (max-height: 500px) and (pointer: coarse)";

pub fn is_phone_window() -> bool {
    matches_window(PHONE_WINDOW)
}

pub fn is_low_phone_window() -> bool {
    matches_window(LOW_PHONE_WINDOW)
}

fn matches_window(condition: &str) -> bool {
    window().match_media(condition).ok().flatten().is_some_and(|query| query.matches())
}

#[cfg(test)]
mod tests {
    use super::{LOW_PHONE_WINDOW, PHONE_WINDOW};

    fn conditions(styles: &str) -> Vec<Vec<String>> {
        styles
            .lines()
            .filter_map(|line| line.strip_prefix("@media ")?.strip_suffix(" {"))
            .map(|condition| condition.split(", ").map(str::to_string).collect())
            .collect()
    }

    #[test]
    fn the_phone_styles_hold_in_phone_windows_only() {
        let phones: Vec<&str> = PHONE_WINDOW.split(", ").collect();
        for styles in [
            include_str!("../../styles/phone.css"),
            include_str!("../../styles/phone-strips.css"),
            include_str!("../../styles/phone-live-map.css"),
            include_str!("../../styles/phone-pages.css"),
        ] {
            let conditions = conditions(styles);
            assert!(conditions.iter().any(|condition| *condition == phones), "{conditions:?}");
            for part in conditions.iter().flatten() {
                assert!(phones.iter().any(|phone| part.contains(phone)), "{part}");
            }
        }
    }

    #[test]
    fn a_low_phone_window_is_the_same_for_the_styles() {
        let low: Vec<&str> = LOW_PHONE_WINDOW.split(", ").collect();
        assert!(conditions(include_str!("../../styles/phone-live-map.css")).iter().any(|condition| *condition == low));
    }

    /// They lay the page out for narrow windows; the phone styles build on them.
    #[test]
    fn a_phone_on_its_side_gets_the_styles_of_narrow_windows() {
        let on_its_side = PHONE_WINDOW.split(", ").nth(1).unwrap();
        for styles in [
            include_str!("../../styles/shell.css"),
            include_str!("../../styles/workspace-docks.css"),
            include_str!("../../styles/workspace-inspector.css"),
            include_str!("../../styles/workspace-zones.css"),
        ] {
            let expected = vec!["(max-width: 820px)".to_string(), on_its_side.to_string()];
            assert!(conditions(styles).contains(&expected));
        }
    }
}
