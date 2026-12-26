mod answer;
mod count_basis;
pub mod daily;
mod filter_address;
pub mod heatmap;
mod hour_headings;
pub mod labels;

use gloo_net::http::Request;
use leptos::prelude::*;
use leptos::task::spawn_local;
use leptos_router::components::{Outlet, A};
use leptos_router::hooks::use_location;
use serde::Deserialize;

pub use filter_address::AnalysisFilters;

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct ClassifierCount {
    name: String,
    #[allow(dead_code)]
    count: u32,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct ClassifiersResponse {
    classifiers: Vec<ClassifierCount>,
}

#[component]
pub fn AnalysisLayout() -> impl IntoView {
    let filters = AnalysisFilters::from_address();
    provide_context(filters);

    let classifiers: RwSignal<Vec<ClassifierCount>> = RwSignal::new(Vec::new());
    Effect::new(move |_| {
        spawn_local(async move {
            if let Ok(resp) = Request::get("/api/v1/analytics/classifiers").send().await {
                if resp.ok() {
                    if let Ok(d) = resp.json::<ClassifiersResponse>().await {
                        classifiers.set(d.classifiers);
                    }
                }
            }
        });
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
                {move || classifiers.get().into_iter().map(|c| {
                    view! {
                        <ClassifierChip filters=filters value=Some(c.name.clone()) label=c.name.clone() />
                    }
                }).collect_view()}
            </div>
            <count_basis::CountBasisChoice filters />
            <div class="page-content">
                <Outlet />
            </div>
        </div>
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
