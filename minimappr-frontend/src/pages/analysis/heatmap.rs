use crate::analysis_filters::RollingWindow;
use crate::api::{ExcludedCalls, HeatmapResponse};
use crate::layers::heatmap::draw_heatmap_bins;
use crate::map::bindings as lfi;
use crate::pages::analysis::answer::{load_analysis_answer, AnalysisAnswer};
use crate::pages::analysis::filter_address::{
    filter_summary_text, shared_request_parameters, AnalysisFilters, AnalysisPage, WindowButton,
};
use crate::url_encoding::encode_uri_component_pure;
use leptos::prelude::*;
use leptos::task::spawn_local;

const BIN_DEGREES: &str = "0.0001";
const MOST_BINS_DRAWN: u32 = 5_000;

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
            let window = filters.rolling_window().as_parameter();
            let label = values.label.as_deref().map(|label| format!("&label={}", encode_uri_component_pure(label)));
            format!(
                "/api/v1/analytics/heatmap?window={window}&bin={BIN_DEGREES}&max_bins={MOST_BINS_DRAWN}{}{}",
                shared_request_parameters(&values),
                label.unwrap_or_default()
            )
        })
    });
    let answer = load_analysis_answer::<HeatmapResponse>(request_address);

    // Init the MapLibre map then invalidate size so flex layout dimensions settle.
    Effect::new(move |init_done: Option<bool>| {
        if init_done.is_none() {
            lfi::init(44.987, -93.258, 13);
            // Delay longer than the 100ms in init() to catch post-flex-layout sizing.
            spawn_local(async move {
                gloo_timers::future::TimeoutFuture::new(250).await;
                lfi::invalidate_map_size();
            });
        }
        true
    });
    // After the map exists. Old points go at once: they do not answer the new filters.
    Effect::new(move |_| {
        answer.with(|answer| match answer {
            AnalysisAnswer::Loaded(heatmap) => draw(heatmap),
            AnalysisAnswer::Loading | AnalysisAnswer::Failed(_) => lfi::clear_heatmap(),
        });
    });

    // Clean up heatmap when view unmounts to avoid leftover layers on COP map.
    on_cleanup(|| {
        lfi::clear_heatmap();
    });

    let period_text = move || {
        let values = filters.values();
        let summary = filter_summary_text(filters.rolling_window().as_text(), &values);
        match &values.label {
            Some(label) => format!("{label} · {summary}"),
            None => summary,
        }
    };
    let map_message = move || {
        answer.with(|answer| match answer {
            AnalysisAnswer::Loading => Some("Loading…"),
            AnalysisAnswer::Failed(_) => Some("The heatmap could not be loaded"),
            AnalysisAnswer::Loaded(heatmap) => heatmap.bins.is_empty().then_some("No located calls in this period"),
        })
    };

    view! {
        <div class="heatmap-view">
            <div class="daily-toolbar">
                {RollingWindow::ALL.map(|window| view! { <WindowButton filters window /> }).collect_view()}
                <span class="analysis-filter-summary">{period_text}</span>
                <span class="analysis-count-summary">
                    {move || answer.with(|answer| match answer {
                        AnalysisAnswer::Loaded(heatmap) => located_calls_text(heatmap),
                        AnalysisAnswer::Loading | AnalysisAnswer::Failed(_) => String::new(),
                    })}
                </span>
                <span class="daily-error" role="alert">{move || answer.with(AnalysisAnswer::failure_text)}</span>
            </div>
            <div class="leaflet-container-wrap heatmap-map-wrap">
                <div id="mmp-map"></div>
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
