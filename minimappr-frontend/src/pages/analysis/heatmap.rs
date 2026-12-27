use crate::analysis_filters::RollingWindow;
use crate::api::{ExcludedCalls, HeatmapResponse};
use crate::layers::heatmap::draw_heatmap_bins;
use crate::map::bindings as lfi;
use crate::pages::analysis::answer::{load_analysis_answer, AnalysisAnswer};
use crate::pages::analysis::filter_address::{shared_request_parameters, AnalysisFilters, AnalysisPage};
use crate::pages::analysis::filter_controls::{FilterSummary, WindowButtons};
use crate::pages::analysis::keyboard_place::wait_until_in_document;
use crate::pages::analysis::links::{calls_address, label_history_address, AddressLink};
use crate::pages::analysis::loading_notice::LoadingNotice;
use crate::pages::analysis::period::period_request_parameters;
use crate::url_encoding::encode_uri_component_pure;
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;

const BIN_DEGREES: &str = "0.0001";
const MOST_BINS_DRAWN: u32 = 5_000;
/// Until the flex layout has given the map its size.
const LAYOUT_SETTLE_MS: u32 = 250;

/// "9 located calls in 3 places. Not on the map: 1 with a direction only, 10 heard without a position"
fn located_calls_text(heatmap: &HeatmapResponse) -> String {
    let calls = if heatmap.located_calls == 1 { "located call" } else { "located calls" };
    let places = if heatmap.bin_count == 1 { "place" } else { "places" };
    let drawn = heatmap.bins.len();
    let busiest = if drawn < heatmap.bin_count as usize {
        format!(", the {drawn} busiest shown")
    } else {
        String::new()
    };
    let located = format!("{} {calls} in {} {places}{busiest}", heatmap.located_calls, heatmap.bin_count);
    match excluded_calls_text(&heatmap.excluded) {
        Some(excluded) => format!("{located}. Not on the map: {excluded}"),
        None => located,
    }
}

fn excluded_calls_text(excluded: &ExcludedCalls) -> Option<String> {
    let reasons = [
        (excluded.direction_only, "with a direction only"),
        (excluded.heard_only, "heard without a position"),
        (excluded.no_map_position, "without map coordinates"),
    ];
    let texts: Vec<String> =
        reasons.iter().filter(|(count, _)| *count > 0).map(|(count, reason)| format!("{count} {reason}")).collect();
    (!texts.is_empty()).then(|| texts.join(", "))
}

fn draw(heatmap: &HeatmapResponse) {
    draw_heatmap_bins(&heatmap.bins);
    if !heatmap.bins.is_empty() {
        let corners = js_sys::Array::new();
        for bin in &heatmap.bins {
            corners.push(&js_sys::Array::of2(&bin.lat.into(), &bin.lon.into()));
        }
        lfi::fit_bounds_latlons(&corners.into());
    }
    lfi::invalidate_map_size();
}

/// Where located calls came from, over the chosen period; `label=` in the address narrows it to one label.
#[component]
pub fn GeoHeatmapView() -> impl IntoView {
    let filters = use_context::<AnalysisFilters>().expect("AnalysisFilters context provided by AnalysisLayout");
    let request_address = Memo::new(move |_| {
        filters.is_open(AnalysisPage::Heatmap).then(|| {
            let values = filters.values();
            let label = values.label.as_deref().map(|label| format!("&label={}", encode_uri_component_pure(label)));
            format!(
                "/api/v1/analytics/heatmap?{}&bin={BIN_DEGREES}&max_bins={MOST_BINS_DRAWN}{}{}",
                period_request_parameters(&values),
                shared_request_parameters(&values),
                label.unwrap_or_default()
            )
        })
    });
    let answer = load_analysis_answer::<HeatmapResponse>(request_address);

    // Opened from another page, this view is built before it is in the document,
    // where the map looks for its container.
    let map_container = NodeRef::<leptos::html::Div>::new();
    let map_exists = RwSignal::new(false);
    Effect::new(move |_| {
        let Some(container) = map_container.get() else { return };
        spawn_local(async move {
            if !wait_until_in_document(&container, || map_exists.try_get_untracked().is_none()).await {
                return;
            }
            lfi::init(44.987, -93.258, 13);
            map_exists.set(true);
            TimeoutFuture::new(LAYOUT_SETTLE_MS).await;
            lfi::invalidate_map_size();
        });
    });
    // Points given before the map exists would be lost. Old ones go at once: they do not answer the new filters.
    Effect::new(move |_| {
        if !map_exists.get() {
            return;
        }
        answer.with(|answer| match answer {
            AnalysisAnswer::Loaded(heatmap) => draw(heatmap),
            AnalysisAnswer::Loading | AnalysisAnswer::Failed(_) => draw_heatmap_bins(&[]),
        });
    });

    // Clean up heatmap when view unmounts to avoid leftover layers on COP map.
    on_cleanup(|| {
        lfi::clear_heatmap();
    });

    let label = Memo::new(move |_| filters.values().label);
    let map_message = move || {
        answer.with(|answer| match answer {
            AnalysisAnswer::Loading => Some(view! { <LoadingNotice /> }.into_any()),
            AnalysisAnswer::Failed(_) => Some("The heatmap could not be loaded".into_any()),
            AnalysisAnswer::Loaded(heatmap) => {
                heatmap.bins.is_empty().then(|| "No located calls in this period".into_any())
            },
        })
    };

    let toolbar = NodeRef::<leptos::html::Div>::new();
    filters.focus_followed_link_when_shown(toolbar);

    view! {
        <div class="heatmap-view">
            <div class="daily-toolbar" node_ref=toolbar>
                {move || label.get().map(|label| {
                    let history_address = {
                        let label = label.clone();
                        Signal::derive(move || label_history_address(&filters.values(), &label))
                    };
                    let all_calls_address = Signal::derive(move || {
                        let values = filters.values();
                        calls_address(&values, &label, values.time_span.clone())
                    });
                    view! {
                        <button type="button" class="btn-sm" on:click=move |_| filters.change(|values| values.label = None)>
                            "Show all labels"
                        </button>
                        <AddressLink filters address=history_address><span class="btn-sm">"History"</span></AddressLink>
                        <AddressLink filters address=all_calls_address><span class="btn-sm">"Calls"</span></AddressLink>
                    }
                })}
                <WindowButtons filters windows=&RollingWindow::ALL />
                <FilterSummary filters names_label=true />
                <span class="analysis-count-summary">
                    {move || answer.with(|answer| match answer {
                        AnalysisAnswer::Loaded(heatmap) => located_calls_text(heatmap),
                        AnalysisAnswer::Loading | AnalysisAnswer::Failed(_) => String::new(),
                    })}
                </span>
                <span class="daily-error" role="alert">{move || answer.with(AnalysisAnswer::failure_text)}</span>
            </div>
            <div class="leaflet-container-wrap heatmap-map-wrap">
                <div id="mmp-map" node_ref=map_container></div>
                {move || map_message().map(|message| view! {
                    <div class="heatmap-map-message"><span>{message}</span></div>
                })}
            </div>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::HeatmapBin;

    fn heatmap(located_calls: u32, bin_count: u32, drawn: usize, excluded: [u32; 3]) -> HeatmapResponse {
        let [direction_only, heard_only, no_map_position] = excluded;
        HeatmapResponse {
            bins: vec![HeatmapBin { lat: 45.0, lon: -93.0, weight: 1 }; drawn],
            bin_count,
            located_calls,
            excluded: ExcludedCalls { direction_only, heard_only, no_map_position },
        }
    }

    #[test]
    fn the_text_counts_what_is_not_on_the_map() {
        assert_eq!(
            located_calls_text(&heatmap(9, 3, 3, [1, 10, 0])),
            "9 located calls in 3 places. Not on the map: 1 with a direction only, 10 heard without a position"
        );
        assert_eq!(located_calls_text(&heatmap(1, 1, 1, [0, 0, 0])), "1 located call in 1 place");
        assert_eq!(
            located_calls_text(&heatmap(9_000, 7_000, 5_000, [0, 0, 2])),
            "9000 located calls in 7000 places, the 5000 busiest shown. Not on the map: 2 without map coordinates"
        );
    }
}
