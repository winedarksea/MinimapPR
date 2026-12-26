//! A square as the first outline: the way to add a zone without a pointer.

use super::draft::{StarterSquare, ZoneDraft};
use crate::components::draft::NumberDraft;
use crate::components::number_field::NumberInput;
use crate::components::number_rules::NumberRules;
use crate::map::bindings::{fit_map_to_zone_draft, free_map_center};
use leptos::prelude::*;

pub const DEFAULT_HALF_WIDTH_M: f64 = 25.0;
/// Up to 20 km across: more than the farthest call that can be located.
const HALF_WIDTH_RULES: NumberRules = NumberRules::required().between(1.0, 10_000.0);

fn place(draft: RwSignal<Option<ZoneDraft>>, square: StarterSquare) {
    draft.update(|draft| {
        if let Some(draft) = draft {
            draft.place_square(square);
        }
    });
    request_animation_frame(fit_map_to_zone_draft);
}

fn set_size_problem(draft: RwSignal<Option<ZoneDraft>>, problem: Option<String>) {
    draft.update(|draft| {
        if let Some(draft) = draft {
            draft.set_square_size_problem(problem);
        }
    });
}

/// Shown while there are no points, or the square is as it was placed.
#[component]
pub fn StarterSquareRow(draft: RwSignal<Option<ZoneDraft>>) -> impl IntoView {
    let square = Memo::new(move |_| draft.with(|draft| draft.as_ref().and_then(|draft| draft.square())));
    let is_offered = Memo::new(move |_| {
        draft.with(|draft| draft.as_ref().is_some_and(|draft| draft.points().is_empty() || draft.square().is_some()))
    });
    let first_half_width = square.get_untracked().map_or(DEFAULT_HALF_WIDTH_M, |square| square.half_width_m);
    let half_width = NumberDraft::starting_with("Half-width", HALF_WIDTH_RULES, &first_half_width.to_string());
    // Back from another page the field shows the size of the square on the map again.
    set_size_problem(draft, None);
    let error = move || {
        // With a square on the map the text must not differ from it in silence.
        half_width.error().or_else(|| square.get().and_then(|_| HALF_WIDTH_RULES.parse(&half_width.text().get()).err()))
    };
    let resize = move |text: String| {
        // The field would no longer say what is on the map.
        if draft.with_untracked(|draft| draft.as_ref().is_some_and(ZoneDraft::is_saving)) {
            return;
        }
        half_width.text().change(text);
        let Some(square) = square.get_untracked() else { return };
        match half_width.value_to_send() {
            Ok(Some(half_width_m)) => place(draft, StarterSquare { half_width_m, ..square }),
            Ok(None) => {}
            Err(problem) => set_size_problem(draft, Some(problem)),
        }
    };
    let place_square = move |_| {
        let Ok(Some(half_width_m)) = half_width.value_to_send() else { return };
        match free_map_center().as_deref() {
            Some(&[lat, lon]) => place(draft, StarterSquare { center: [lat, lon], half_width_m }),
            _ => draft.update(|draft| {
                if let Some(draft) = draft {
                    draft.save_failed("The map is not ready yet.".to_string());
                }
            }),
        }
    };
    move || is_offered.get().then(|| view! {
        <div class="zone-editor-square" role="group" aria-label="Start with a square">
            <span>"Square, half-width"</span>
            <NumberInput
                label="Half-width in metres"
                rules=HALF_WIDTH_RULES
                text=Signal::derive(move || half_width.text().get())
                on_text=Callback::new(resize)
                error=Signal::derive(error)
            />
            <span>"m"</span>
            {move || square.get().is_none().then(|| view! {
                <button type="button" class="btn-sm" on:click=place_square>"Place in the middle of the map"</button>
            })}
        </div>
    })
}
