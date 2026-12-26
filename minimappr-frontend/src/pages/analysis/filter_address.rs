//! The filters of the Analysis pages live in the address and nowhere else, so
//! a request, the text beside its answer and every link agree.

use crate::analysis_filters::{unreadable_address_parts, AnalysisFilterValues, RollingWindow};
use crate::browser_time_zone::browser_time_zone;
use crate::pages::analysis::count_basis::basis_name;
use crate::pages::analysis::keyboard_place::FollowedLinks;
use crate::url_encoding::{decode_path_part, encode_uri_component_pure};
use leptos::prelude::*;
use leptos_router::hooks::{use_location, use_navigate};
use leptos_router::NavigateOptions;
use std::rc::Rc;

pub const LABEL_HISTORY_PATH: &str = "/analysis/labels/";
pub const HEATMAP_PATH: &str = "/analysis/heatmap";
pub const CALLS_PATH: &str = "/analysis/calls";
const TIME_ZONE_PARAMETER: &str = "tz";
const TIME_ZONE_ASSIGNMENT: &str = "tz=";
/// They belong to the count that was opened, not to the next page.
const TIME_SPAN_PARAMETERS: [&str; 2] = ["start", "end"];

type Navigate = Rc<dyn Fn(&str, NavigateOptions)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalysisPage {
    Daily,
    Labels,
    LabelHistory,
    Heatmap,
    /// The calls behind a count.
    Calls,
}

impl AnalysisPage {
    fn of_path(path: &str) -> Option<Self> {
        match path.trim_end_matches('/') {
            "/analysis" | "/analysis/daily" => Some(Self::Daily),
            "/analysis/labels" => Some(Self::Labels),
            HEATMAP_PATH => Some(Self::Heatmap),
            CALLS_PATH => Some(Self::Calls),
            other => other.starts_with(LABEL_HISTORY_PATH).then_some(Self::LabelHistory),
        }
    }

    fn default_window(self) -> RollingWindow {
        match self {
            Self::Daily => RollingWindow::OneDay,
            Self::Labels | Self::LabelHistory | Self::Calls => RollingWindow::ThirtyDays,
            Self::Heatmap => RollingWindow::OneHour,
        }
    }
}

#[derive(Clone, Copy)]
pub struct AnalysisFilters {
    /// `None` = all classifiers.
    pub classifier: Memo<Option<String>>,
    values: Memo<AnalysisFilterValues>,
    path: Memo<String>,
    raw_query: Memo<String>,
    navigate: StoredValue<Navigate, LocalStorage>,
    followed_links: FollowedLinks,
}

impl AnalysisFilters {
    /// Needs the router above it.
    pub fn from_address() -> Self {
        let location = use_location();
        let (path, raw_query) = (location.pathname, location.search);
        let browser_zone = browser_time_zone();
        let values = Memo::new(move |_| {
            let mut values = AnalysisFilterValues::from_query_string(&raw_query.get(), default_window_of_path(&path.get()));
            values.time_zone.get_or_insert_with(|| browser_zone.clone());
            values
        });
        let navigate: Navigate = Rc::new(use_navigate());
        write_time_zone_into_address(path, raw_query, navigate.clone());
        Self {
            classifier: Memo::new(move |_| values.with(|values| values.classifier.clone())),
            values,
            path,
            raw_query,
            navigate: StoredValue::new_local(navigate),
            followed_links: FollowedLinks::new(),
        }
    }

    /// A page is still mounted for a moment after its address was left; it must
    /// not send requests with the filters of the next one.
    pub fn is_open(self, page: AnalysisPage) -> bool {
        AnalysisPage::of_path(&self.path.get()) == Some(page)
    }

    /// Tracked. The time zone is always filled in.
    pub fn values(self) -> AnalysisFilterValues {
        self.values.get()
    }

    pub fn change(self, change: impl FnOnce(&mut AnalysisFilterValues)) {
        let mut values = self.values.get_untracked();
        change(&mut values);
        self.open(&format!("{}?{}", self.path.get_untracked(), values.to_query_string()), false);
    }

    /// The parts of the address the pages had to leave out, as they are written there.
    pub fn unreadable_parts(self) -> Vec<String> {
        self.raw_query.with(|query| unreadable_address_parts(query))
    }

    pub fn follow_link(self, address: &str) {
        self.followed_links.remember(self.path.get_untracked(), address.to_string());
        self.open(address, true);
    }

    pub fn focus_heading_when_shown(self, heading: NodeRef<leptos::html::H2>) {
        self.followed_links.focus_heading_when_shown(heading);
    }

    pub fn focus_followed_link_when_shown(self, links: NodeRef<leptos::html::Div>) {
        self.followed_links.focus_followed_link_when_shown(self.path.get_untracked(), links);
    }

    /// Go to an address of this app as it is written. A click on a plain link
    /// decodes the path on its way to the address bar, which breaks `%`.
    fn open(self, address: &str, scroll: bool) {
        self.navigate.with_value(|navigate| navigate(address, NavigateOptions { scroll, ..Default::default() }));
    }

    /// Another Analysis page with the filters chosen so far; one without any keeps its own default period.
    pub fn address_with_filters(self, path: &str) -> String {
        let query = self.raw_query.get();
        let query = without_parameters(&query, &TIME_SPAN_PARAMETERS);
        if query.is_empty() { path.to_string() } else { format!("{path}?{query}") }
    }

    /// The label whose history the address names. From the raw path, because a
    /// route parameter would not tell a broken escape from a label.
    pub fn label_of_history(self) -> Option<String> {
        label_in_history_path(&self.path.get())
    }
}

/// So that the address, sent to another zone, shows the same hours there.
fn write_time_zone_into_address(path: Memo<String>, raw_query: Memo<String>, navigate: Navigate) {
    Effect::new(move |_| {
        let (path, query) = (path.get(), raw_query.get());
        let Some(page) = AnalysisPage::of_path(&path) else { return };
        if AnalysisFilterValues::from_query_string(&query, page.default_window()).time_zone.is_some() {
            return;
        }
        // An unreadable zone stays: the notice about it reads the address.
        if unreadable_address_parts(&query).iter().any(|part| part.starts_with(TIME_ZONE_ASSIGNMENT)) {
            return;
        }
        // The router shows a followed link's page before it puts its address in the bar. Until
        // then the bar holds the page the link is on, and replacing that would lose it.
        let replace = is_in_the_address_bar(&path, &query);
        let query = query_with_time_zone(&query, &browser_time_zone());
        navigate(&format!("{path}?{query}"), NavigateOptions { replace, scroll: false, ..Default::default() });
    });
}

fn is_in_the_address_bar(path: &str, raw_query: &str) -> bool {
    let bar = window().location();
    bar.pathname().is_ok_and(|shown| shown == path)
        && bar.search().is_ok_and(|shown| shown.trim_start_matches('?') == raw_query.trim_start_matches('?'))
}

/// The period and basis stay unwritten: each page has its own default, the same everywhere.
fn query_with_time_zone(raw_query: &str, time_zone: &str) -> String {
    let others = without_parameters(raw_query, &[TIME_ZONE_PARAMETER]);
    let separator = if others.is_empty() { "" } else { "&" };
    format!("{others}{separator}{TIME_ZONE_PARAMETER}={}", encode_uri_component_pure(time_zone))
}

fn without_parameters(raw_query: &str, names: &[&str]) -> String {
    raw_query
        .trim_start_matches('?')
        .split('&')
        .filter(|pair| !pair.is_empty() && !names.contains(&pair.split('=').next().unwrap_or_default()))
        .collect::<Vec<_>>()
        .join("&")
}

fn default_window_of_path(path: &str) -> RollingWindow {
    AnalysisPage::of_path(path).unwrap_or(AnalysisPage::Daily).default_window()
}

fn label_in_history_path(path: &str) -> Option<String> {
    decode_path_part(path.strip_prefix(LABEL_HISTORY_PATH)?)
}

/// The filters every counting request carries besides its period: "&basis=…&tz=…&classifier=…".
pub fn shared_request_parameters(values: &AnalysisFilterValues) -> String {
    let basis = Some(values.basis.as_parameter().to_string());
    [("basis", &basis), ("tz", &values.time_zone), ("classifier", &values.classifier)]
        .into_iter()
        .filter_map(|(name, value)| Some(format!("&{name}={}", encode_uri_component_pure(value.as_ref()?))))
        .collect()
}

/// "Last 7 days · classifier BirdNET · corrected names · time zone America/Chicago"
pub fn filter_summary_text(period_text: &str, values: &AnalysisFilterValues) -> String {
    let classifier = match &values.classifier {
        Some(classifier) => format!("classifier {classifier}"),
        None => "all classifiers".to_string(),
    };
    let zone = values.time_zone.as_deref().unwrap_or("unknown");
    format!("{period_text} · {classifier} · {} · time zone {zone}", basis_name(values.basis).to_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis_filters::CountBasis;

    #[test]
    fn a_label_survives_its_history_path() {
        for label in ["American Robin", "AC/DC", "St. Vincent Amazon", "100% sure", "%41", "a+b", "Pájaro 鳥"] {
            let path = format!("{LABEL_HISTORY_PATH}{}", encode_uri_component_pure(label));
            assert_eq!(label_in_history_path(&path).as_deref(), Some(label));
        }
        assert_eq!(label_in_history_path("/analysis/labels/a+b").as_deref(), Some("a+b"));
        for path in ["/analysis/labels", "/analysis/labels/", "/analysis/labels/%zz", "/audio/d/call-0"] {
            assert_eq!(label_in_history_path(path), None, "{path}");
        }
    }

    #[test]
    fn each_page_opens_with_its_own_period() {
        for (path, page, window) in [
            ("/analysis", AnalysisPage::Daily, RollingWindow::OneDay),
            ("/analysis/daily/", AnalysisPage::Daily, RollingWindow::OneDay),
            ("/analysis/labels/", AnalysisPage::Labels, RollingWindow::ThirtyDays),
            ("/analysis/labels/American%20Robin", AnalysisPage::LabelHistory, RollingWindow::ThirtyDays),
            ("/analysis/heatmap", AnalysisPage::Heatmap, RollingWindow::OneHour),
            ("/analysis/calls", AnalysisPage::Calls, RollingWindow::ThirtyDays),
        ] {
            assert_eq!(AnalysisPage::of_path(path), Some(page), "{path}");
            assert_eq!(default_window_of_path(path), window, "{path}");
        }
        assert_eq!(AnalysisPage::of_path("/audio/d/call-0"), None);
    }

    #[test]
    fn only_the_named_parameters_leave_the_query() {
        let query = "window=7d&start=a%2B1&end=b&label=start%3D1&tz=&basis=model";
        assert_eq!(without_parameters(query, &TIME_SPAN_PARAMETERS), "window=7d&label=start%3D1&tz=&basis=model");
        assert_eq!(query_with_time_zone("tz=&window=7d", "Asia/Kolkata"), "window=7d&tz=Asia%2FKolkata");
        assert_eq!(query_with_time_zone("", "UTC"), "tz=UTC");
    }

    #[test]
    fn the_summary_names_period_classifier_and_zone() {
        let mut values = AnalysisFilterValues::with_default_window(RollingWindow::SevenDays);
        values.time_zone = Some("America/Chicago".to_string());
        assert_eq!(
            filter_summary_text("Last 7 days", &values),
            "Last 7 days · all classifiers · corrected names · time zone America/Chicago"
        );
        assert_eq!(shared_request_parameters(&values), "&basis=corrected&tz=America%2FChicago");
        values.basis = CountBasis::Model;
        values.classifier = Some("birdnet".to_string());
        assert_eq!(shared_request_parameters(&values), "&basis=model&tz=America%2FChicago&classifier=birdnet");
        assert_eq!(
            filter_summary_text("Last 7 days", &values),
            "Last 7 days · classifier birdnet · model names · time zone America/Chicago"
        );
    }
}
