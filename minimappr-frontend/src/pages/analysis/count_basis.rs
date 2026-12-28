//! Which label a call counts under: the choice, and words for what the numbers mean.
//! The server's definition is in `minimappr/storage/analytics_detection_filter.py`.

use crate::analysis_filters::CountBasis;
use crate::pages::analysis::filter_address::AnalysisFilters;
use leptos::prelude::*;

pub fn basis_name(basis: CountBasis) -> &'static str {
    match basis {
        CountBasis::Corrected => "Corrected names",
        CountBasis::Model => "Model names",
        CountBasis::Confirmed => "Confirmed only",
    }
}

fn basis_explanation(basis: CountBasis) -> &'static str {
    match basis {
        CountBasis::Corrected => "A person's correction replaces the model's name, and rejected calls are left out.",
        CountBasis::Model => "Every call counts under the name the model gave it, whatever a person decided.",
        CountBasis::Confirmed => "Only calls a person confirmed or corrected.",
    }
}

/// "71 calls of 70 labels, the 64 most heard shown"
pub fn call_total_text(total: u32, label_count: u32, labels_shown: usize) -> String {
    let calls = if total == 1 { "call" } else { "calls" };
    let labels = if label_count == 1 { "label" } else { "labels" };
    let shown = if labels_shown < label_count as usize {
        format!("the {labels_shown} most heard shown")
    } else {
        "all shown".to_string()
    };
    format!("{total} {calls} of {label_count} {labels}, {shown}")
}

/// The choice of basis and, beside it, what the numbers of every Analysis page count.
#[component]
pub fn CountBasisChoice(filters: AnalysisFilters) -> impl IntoView {
    let chosen = Memo::new(move |_| filters.values().basis);
    view! {
        <div class="classifier-filter-row" role="group" aria-label="Which names to count">
            <span class="classifier-filter-label">"Count"</span>
            {CountBasis::ALL.map(|basis| view! {
                <button
                    type="button"
                    class="btn-sm classifier-chip"
                    class:active=move || chosen.get() == basis
                    aria-pressed=move || (chosen.get() == basis).to_string()
                    on:click=move |_| filters.change(|values| values.basis = basis)
                >{basis_name(basis)}</button>
            }).collect_view()}
            <span class="count-basis-note">
                {move || basis_explanation(chosen.get())}
                " Counts are calls, those with a low ID score included, not individual animals or things."
            </span>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_total_says_how_many_labels_are_shown() {
        assert_eq!(call_total_text(71, 70, 64), "71 calls of 70 labels, the 64 most heard shown");
        assert_eq!(call_total_text(9, 3, 3), "9 calls of 3 labels, all shown");
        assert_eq!(call_total_text(1, 1, 1), "1 call of 1 label, all shown");
    }
}
