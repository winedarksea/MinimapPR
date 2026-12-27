//! Which warnings of the live map are not on the screen. In a low window they scroll away with the
//! page, and one that comes later would go unnoticed; the panel switcher then has a mark.

use crate::live_status::warnings::WarningKind;
use crate::live_status::StatusTone;
use leptos::html::Div;
use leptos::prelude::*;
use wasm_bindgen::prelude::Closure;
use wasm_bindgen::JsCast;
use web_sys::{IntersectionObserver, IntersectionObserverEntry, IntersectionObserverInit};

const LEAST_VISIBLE_SHARE: f64 = 0.6;

#[derive(Clone, Copy)]
pub struct WarningsOutOfView(RwSignal<Vec<WarningKind>>);

pub fn provide_warnings_out_of_view() {
    provide_context(WarningsOutOfView(RwSignal::new(Vec::new())));
}

pub fn use_warnings_out_of_view() -> WarningsOutOfView {
    use_context::<WarningsOutOfView>().expect("WarningsOutOfView")
}

/// The value of `data-warning` on the line of the warning.
pub fn element_name(kind: WarningKind) -> String {
    format!("{kind:?}")
}

fn most_serious(kinds: &[WarningKind]) -> Option<WarningKind> {
    kinds.iter().find(|kind| kind.tone() == StatusTone::Danger).or(kinds.first()).copied()
}

impl WarningsOutOfView {
    pub fn most_serious(self) -> Option<WarningKind> {
        self.0.with(|kinds| most_serious(kinds))
    }

    fn set(self, kind: WarningKind, is_out_of_view: bool) {
        // The app may be gone when an observer reports for the last time.
        let Some(is_known) = self.0.try_with_untracked(|kinds| kinds.contains(&kind)) else { return };
        match (is_known, is_out_of_view) {
            (false, true) => self.0.update(|kinds| kinds.push(kind)),
            (true, false) => self.0.update(|kinds| kinds.retain(|known| *known != kind)),
            _ => {}
        }
    }

    /// Call it in the component that draws the line of the warning.
    pub fn watch(self, kind: WarningKind, line: NodeRef<Div>) {
        let on_change = StoredValue::new_local(Closure::<dyn FnMut(js_sys::Array)>::new(move |entries: js_sys::Array| {
            let latest = entries.iter().last().and_then(|entry| entry.dyn_into::<IntersectionObserverEntry>().ok());
            if let Some(latest) = latest {
                self.set(kind, latest.intersection_ratio() < LEAST_VISIBLE_SHARE);
            }
        }));
        let options = IntersectionObserverInit::new();
        options.set_threshold(&LEAST_VISIBLE_SHARE.into());
        let observer = on_change.with_value(|on_change| {
            IntersectionObserver::new_with_options(on_change.as_ref().unchecked_ref(), &options)
                .expect("a share between 0 and 1 is a valid threshold")
        });
        let observer = StoredValue::new_local(observer);
        Effect::new(move |_| {
            if let Some(line) = line.get() {
                observer.with_value(|observer| observer.observe(&line));
            }
        });
        on_cleanup(move || {
            observer.with_value(IntersectionObserver::disconnect);
            self.set(kind, false);
        });
    }

    pub fn scroll_to_most_serious(self) {
        let Some(kind) = self.0.with_untracked(|kinds| most_serious(kinds)) else { return };
        let selector = format!("[data-warning=\"{}\"]", element_name(kind));
        if let Some(line) = document().query_selector(&selector).ok().flatten() {
            line.scroll_into_view();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mark_stands_for_the_most_serious_warning() {
        assert_eq!(most_serious(&[]), None);
        let kinds = [WarningKind::FeedsNotUpdating, WarningKind::NoSensorOnline];
        assert_eq!(most_serious(&kinds), Some(WarningKind::NoSensorOnline));
        assert_eq!(most_serious(&kinds[..1]), Some(WarningKind::FeedsNotUpdating));
    }
}
