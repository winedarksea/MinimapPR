mod answer;
mod call_table;
pub mod calls;
mod count_basis;
mod current_request;
pub mod daily;
mod daily_matrix;
mod filter_address;
mod filter_controls;
pub mod heatmap;
mod hour_headings;
pub(crate) mod keyboard_place;
mod label_history;
pub mod labels;
mod links;
mod loading_notice;
mod period;
mod zoned_time;

use leptos::prelude::*;
use leptos_router::components::{Outlet, A};
use leptos_router::hooks::use_location;
use serde::Deserialize;

use answer::{load_analysis_answer, AnalysisAnswer};
pub use filter_address::AnalysisFilters;

const CLASSIFIERS_ADDRESS: &str = "/api/v1/analytics/classifiers";

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct ClassifierCount {
    name: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct ClassifiersResponse {
    classifiers: Vec<ClassifierCount>,
}

#[component]
pub fn AnalysisLayout() -> impl IntoView {
    let filters = AnalysisFilters::from_address();
    provide_context(filters);

    let classifiers = load_analysis_answer::<ClassifiersResponse>(Memo::new(|_| Some(CLASSIFIERS_ADDRESS.to_string())));
    // With the chosen one, also when it is not in the list: the pages do filter by it.
    let classifier_names = Memo::new(move |_| {
        let mut names: Vec<String> = match classifiers.get() {
            AnalysisAnswer::Loaded(answer) => answer.classifiers.into_iter().map(|classifier| classifier.name).collect(),
            AnalysisAnswer::Loading | AnalysisAnswer::Failed(_) => Vec::new(),
        };
        if let Some(chosen) = filters.classifier.get().filter(|chosen| !names.contains(chosen)) {
            names.push(chosen);
        }
        names
    });

    view! {
        <div class="app-page">
            <nav class="subnav" aria-label="Analysis sections">
                <SubNavLink href="/analysis/daily"   label="Daily" />
                <SubNavLink href="/analysis/labels"  label="Labels" />
                <SubNavLink href="/analysis/heatmap" label="Heatmap" />
            </nav>
            <div class="classifier-filter-row" role="group" aria-label="Filter by classifier">
                <span class="classifier-filter-label">"Classifier"</span>
                <ClassifierChip filters=filters value=None label="All".to_string() />
                {move || classifier_names.get().into_iter().map(|name| {
                    view! { <ClassifierChip filters=filters value=Some(name.clone()) label=name /> }
                }).collect_view()}
                <span class="classifier-filter-error" role="alert">
                    {move || match classifiers.get() {
                        AnalysisAnswer::Failed(reason) => format!("The classifiers could not be listed: {reason}"),
                        AnalysisAnswer::Loading | AnalysisAnswer::Loaded(_) => String::new(),
                    }}
                </span>
            </div>
            <UnreadableAddressNotice filters />
            <count_basis::CountBasisChoice filters />
            <div class="page-content">
                <Outlet />
            </div>
        </div>
    }
}

/// Without it, a page would show other calls than its address asks for and not say so.
#[component]
fn UnreadableAddressNotice(filters: AnalysisFilters) -> impl IntoView {
    let parts = Memo::new(move |_| filters.unreadable_parts());
    move || {
        let parts = parts.get();
        let what = if parts.len() == 1 { "This part" } else { "These parts" };
        (!parts.is_empty()).then(|| view! {
            <p class="unreadable-address-notice" role="alert">
                {format!("{what} of the address could not be read, and the page does without: {}", parts.join(", "))}
            </p>
        })
    }
}

#[component]
fn ClassifierChip(
    filters: AnalysisFilters,
    value: Option<String>,
    label: String,
) -> impl IntoView {
    let is_active = {
        let value = value.clone();
        move || filters.classifier.get() == value
    };
    let is_active_aria = {
        let value = value.clone();
        move || (filters.classifier.get() == value).to_string()
    };
    view! {
        <button
            type="button"
            class="btn-sm classifier-chip"
            class:active=is_active
            aria-pressed=is_active_aria
            on:click=move |_| filters.change(|values| values.classifier = value.clone())
        >{label}</button>
    }
}

#[component]
fn SubNavLink(href: &'static str, label: &'static str) -> impl IntoView {
    let loc = use_location();
    let filters = use_context::<AnalysisFilters>().expect("AnalysisFilters context provided by AnalysisLayout");
    let href_owned = href.to_string();
    let is_active = move || loc.pathname.get().starts_with(href_owned.as_str());
    view! {
        <A href=move || filters.address_with_filters(href) attr:class=move || if is_active() { "active" } else { "" }>
            {label}
        </A>
    }
}
