//! The calls behind a count: same label, period, classifier, basis and zone.

use crate::pages::analysis::answer::{fetch_analysis_answer, load_analysis_answer, AnalysisAnswer, LoadFailure};
use crate::pages::analysis::call_table::CallTable;
use crate::pages::analysis::current_request::CurrentRequest;
use crate::pages::analysis::filter_address::{shared_request_parameters, AnalysisFilters, AnalysisPage};
use crate::pages::analysis::filter_controls::{FilterSummary, WindowButtons, LABEL_WINDOWS};
use crate::pages::analysis::links::{label_heatmap_address, label_history_address, AddressLink};
use crate::pages::analysis::loading_notice::LoadingNotice;
use crate::pages::analysis::period::period_request_parameters;
use crate::state::Detection;
use crate::url_encoding::encode_uri_component_pure;
use leptos::prelude::*;
use serde::Deserialize;

const CALLS_PER_PAGE: u32 = 50;
const LIST_ENDED_TEXT: &str = "This list cannot be continued: too much has changed since it was opened. \
    The calls above stay as they were.";
/// The filters were good for the first page, so a next page is only refused for its cursor.
const REFUSED_CURSOR_STATUS: u16 = 400;

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct CallPage {
    /// Over all pages; the newest page knows best.
    total: u32,
    detections: Vec<Detection>,
    next_cursor: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
enum NextPage {
    NotAsked,
    Loading,
    Failed(String),
    /// Asking again does not help; only a new list does. Holds why that failed, if it did.
    ListEnded { restart_failure: Option<String> },
}

impl NextPage {
    fn is_list_ended(&self) -> bool {
        matches!(self, Self::ListEnded { .. })
    }

    fn button_text(&self) -> &'static str {
        match self {
            Self::NotAsked | Self::Failed(_) => "Show more calls",
            Self::Loading => "Loading…",
            Self::ListEnded { .. } => "Start again with the newest calls",
        }
    }

    fn notice(&self) -> String {
        match self {
            Self::NotAsked | Self::Loading => String::new(),
            Self::Failed(reason) => reason.clone(),
            Self::ListEnded { restart_failure: None } => LIST_ENDED_TEXT.to_string(),
            Self::ListEnded { restart_failure: Some(reason) } => format!("{LIST_ENDED_TEXT} {reason}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct ListedCalls {
    total: u32,
    calls: Vec<Detection>,
    next_cursor: Option<String>,
    next_page: NextPage,
}

impl ListedCalls {
    fn first(page: CallPage) -> Self {
        Self { total: page.total, calls: page.detections, next_cursor: page.next_cursor, next_page: NextPage::NotAsked }
    }

    /// The answer to `cursor`. Dropped when the list has moved on to other filters meanwhile.
    fn continue_with(&mut self, cursor: &str, answer: Result<CallPage, LoadFailure>) {
        if self.next_cursor.as_deref() != Some(cursor) {
            return;
        }
        match answer {
            Ok(page) => {
                self.total = page.total;
                self.calls.extend(page.detections);
                self.next_cursor = page.next_cursor;
                self.next_page = NextPage::NotAsked;
            }
            Err(LoadFailure { status: Some(REFUSED_CURSOR_STATUS), .. }) => {
                self.next_page = NextPage::ListEnded { restart_failure: None };
            }
            Err(failure) => self.next_page = NextPage::Failed(failure.reason),
        }
    }

    /// "3 calls, all listed" or "120 calls, the newest 50 listed"
    fn total_text(&self) -> String {
        let calls = if self.total == 1 { "call" } else { "calls" };
        match self.next_cursor {
            None => format!("{} {calls}, all listed", self.total),
            Some(_) => format!("{} {calls}, the newest {} listed", self.total, self.calls.len()),
        }
    }
}

#[component]
pub fn CallListView() -> impl IntoView {
    let filters = use_context::<AnalysisFilters>().expect("AnalysisFilters context provided by AnalysisLayout");
    let request_address = Memo::new(move |_| {
        filters.is_open(AnalysisPage::Calls).then(|| {
            let values = filters.values();
            let label = values.label.as_deref().map(|label| format!("&label={}", encode_uri_component_pure(label)));
            format!(
                "/api/v1/analytics/detections?{}{}{}&limit={CALLS_PER_PAGE}",
                period_request_parameters(&values),
                shared_request_parameters(&values),
                label.unwrap_or_default()
            )
        })
    });
    let answer = load_analysis_answer::<CallPage>(request_address);
    let listed = RwSignal::new(None::<ListedCalls>);
    Effect::new(move |_| {
        listed.set(match answer.get() {
            AnalysisAnswer::Loaded(page) => Some(ListedCalls::first(page)),
            AnalysisAnswer::Loading | AnalysisAnswer::Failed(_) => None,
        });
    });

    let next_page_request = CurrentRequest::new();
    Effect::new(move |_| {
        request_address.track();
        next_page_request.abort();
    });
    let load_more = move |_| {
        let Some(address) = request_address.get_untracked() else { return };
        let cursor = listed.with_untracked(|listed| {
            listed.as_ref().filter(|listed| listed.next_page != NextPage::Loading)?.next_cursor.clone()
        });
        let Some(cursor) = cursor else { return };
        let is_list_ended =
            listed.with_untracked(|listed| listed.as_ref().is_some_and(|listed| listed.next_page.is_list_ended()));
        listed.update(|listed| {
            if let Some(listed) = listed {
                listed.next_page = NextPage::Loading;
            }
        });
        next_page_request.replace_with(async move {
            if is_list_ended {
                let first_page = fetch_analysis_answer::<CallPage>(&address).await;
                if request_address.try_get_untracked().flatten().as_deref() != Some(address.as_str()) {
                    return; // Other filters, or the page was left.
                }
                match first_page {
                    Ok(page) => answer.set(AnalysisAnswer::Loaded(page)),
                    Err(failure) => listed.update(|listed| {
                        if let Some(listed) = listed {
                            listed.next_page = NextPage::ListEnded { restart_failure: Some(failure.reason) };
                        }
                    }),
                }
                return;
            }
            let next_address = format!("{address}&cursor={}", encode_uri_component_pure(&cursor));
            let page = fetch_analysis_answer::<CallPage>(&next_address).await;
            // Nothing happens when the page was left meanwhile.
            let _ = listed.try_update(|listed| {
                if let Some(listed) = listed {
                    listed.continue_with(&cursor, page);
                }
            });
        });
    };

    let label = Memo::new(move |_| filters.values().label);
    let calls = Memo::new(move |_| listed.with(|listed| listed.as_ref().map(|listed| listed.calls.clone())).unwrap_or_default());
    let has_calls = Memo::new(move |_| calls.with(|calls| !calls.is_empty()));
    let has_more = Memo::new(move |_| listed.with(|listed| listed.as_ref().is_some_and(|listed| listed.next_cursor.is_some())));
    let next_page = Memo::new(move |_| {
        listed.with(|listed| listed.as_ref().map_or(NextPage::NotAsked, |listed| listed.next_page.clone()))
    });
    let heading = NodeRef::<leptos::html::H2>::new();
    filters.focus_heading_when_shown(heading);
    let toolbar = NodeRef::<leptos::html::Div>::new();
    filters.focus_followed_link_when_shown(toolbar);

    view! {
        <div class="labels-view">
            <div class="daily-toolbar" node_ref=toolbar>
                <h2 class="daily-window-label call-list-name" tabindex="-1" node_ref=heading>
                    {move || label.get().unwrap_or_else(|| "All labels".into())}
                </h2>
                {move || label.get().map(|label| {
                    let history_address = {
                        let label = label.clone();
                        Signal::derive(move || label_history_address(&filters.values(), &label))
                    };
                    let heatmap_name = format!("Heatmap of {label}");
                    let heatmap_address = Signal::derive(move || label_heatmap_address(&filters.values(), &label));
                    view! {
                        <AddressLink filters address=history_address><span class="btn-sm">"History"</span></AddressLink>
                        <AddressLink filters address=heatmap_address attr:aria-label=heatmap_name>
                            <span class="btn-sm">"Map →"</span>
                        </AddressLink>
                    }
                })}
                <WindowButtons filters windows=LABEL_WINDOWS />
                <FilterSummary filters />
                <span class="daily-error" role="alert">{move || answer.with(AnalysisAnswer::failure_text)}</span>
            </div>
            <p class="analysis-count-summary call-list-total" role="status">
                {move || listed.with(|listed| listed.as_ref().map(ListedCalls::total_text))}
            </p>
            {move || match answer.get() {
                AnalysisAnswer::Loading => Some(view! { <div class="empty-state"><LoadingNotice /></div> }.into_any()),
                AnalysisAnswer::Loaded(page) if page.detections.is_empty() => {
                    Some(view! { <div class="empty-state">"No calls with these filters"</div> }.into_any())
                }
                AnalysisAnswer::Failed(_) | AnalysisAnswer::Loaded(_) => None,
            }}
            <Show when=move || has_calls.get()>
                <CallTable filters calls />
            </Show>
            <Show when=move || has_more.get()>
                <div class="daily-toolbar">
                    // Not disabled while it loads: that would take the keyboard's place on the page.
                    <button
                        type="button"
                        class="btn-sm"
                        aria-busy=move || (next_page.get() == NextPage::Loading).to_string()
                        on:click=load_more
                    >
                        {move || next_page.with(NextPage::button_text)}
                    </button>
                    <span class="daily-error" role="alert">
                        {move || next_page.with(NextPage::notice)}
                    </span>
                </div>
            </Show>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(total: u32, ids: &[&str], next_cursor: Option<&str>) -> CallPage {
        let detections = ids.iter().map(|id| Detection { event_id: id.to_string(), ..Default::default() }).collect();
        CallPage { total, detections, next_cursor: next_cursor.map(str::to_string) }
    }

    #[test]
    fn pages_follow_each_other_and_the_newest_total_counts() {
        let mut listed = ListedCalls::first(page(4, &["a", "b"], Some("1")));
        assert_eq!(listed.total_text(), "4 calls, the newest 2 listed");
        listed.continue_with("1", Err(LoadFailure { status: Some(503), reason: "busy".to_string() }));
        assert_eq!((listed.calls.len(), &listed.next_page), (2, &NextPage::Failed("busy".to_string())));
        listed.continue_with("1", Ok(page(3, &["c"], None)));
        assert_eq!((listed.total_text().as_str(), listed.calls.len()), ("3 calls, all listed", 3));
        assert_eq!(ListedCalls::first(page(1, &["a"], None)).total_text(), "1 call, all listed");
    }

    #[test]
    fn a_refused_cursor_ends_the_list_and_keeps_its_calls() {
        let mut listed = ListedCalls::first(page(4, &["a", "b"], Some("1")));
        listed.continue_with("1", Err(LoadFailure { status: Some(400), reason: "start again".to_string() }));
        assert!(listed.next_page.is_list_ended());
        assert_eq!(listed.calls.len(), 2);
        assert_eq!(listed.next_page.notice(), LIST_ENDED_TEXT);
        assert!(NextPage::ListEnded { restart_failure: Some("busy".into()) }.notice().ends_with("busy"));
    }

    #[test]
    fn a_page_of_earlier_filters_is_dropped() {
        let mut listed = ListedCalls::first(page(2, &["x"], Some("new")));
        let before = listed.clone();
        listed.continue_with("old", Ok(page(9, &["a"], None)));
        assert_eq!(listed, before);
    }
}
