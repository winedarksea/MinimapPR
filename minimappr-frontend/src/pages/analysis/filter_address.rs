//! The filters of the Analysis pages live in the address and nowhere else, so
//! a request, the text beside its answer and every link agree.

use crate::analysis_filters::{AnalysisFilterValues, AnalysisPeriod, RollingWindow};
use crate::browser_time_zone::browser_time_zone;
use crate::pages::analysis::count_basis::basis_name;
use crate::url_encoding::{decode_query_component, encode_uri_component_pure};
use leptos::prelude::*;
use leptos_router::hooks::{use_location, use_navigate};
use leptos_router::NavigateOptions;
use std::rc::Rc;

const LABEL_HISTORY_PATH: &str = "/analysis/labels/";

type Navigate = Rc<dyn Fn(&str, NavigateOptions)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalysisPage {
    Daily,
    Labels,
    LabelHistory,
    Heatmap,
}

impl AnalysisPage {
    fn of_path(path: &str) -> Option<Self> {
        match path.trim_end_matches('/') {
            "/analysis" | "/analysis/daily" => Some(Self::Daily),
            "/analysis/labels" => Some(Self::Labels),
            "/analysis/heatmap" => Some(Self::Heatmap),
            other => other.starts_with(LABEL_HISTORY_PATH).then_some(Self::LabelHistory),
        }
    }

    fn default_window(self) -> RollingWindow {
        match self {
            Self::Daily => RollingWindow::OneDay,
            Self::Labels | Self::LabelHistory => RollingWindow::ThirtyDays,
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
}

impl AnalysisFilters {
    /// Needs the router above it.
    pub fn from_address() -> Self {
        let location = use_location();
        let (path, raw_query) = (location.pathname, location.search);
        let browser_zone = browser_time_zone();
        let values = Memo::new(move |_| {
            let mut values = AnalysisFilterValues::from_query_string(&raw_query.get(), default_window_of_path(&path.get()));
            // Written out from here on, so a link sent to another zone shows the same hours.
            values.time_zone.get_or_insert_with(|| browser_zone.clone());
            values
        });
        let navigate: Navigate = Rc::new(use_navigate());
        Self {
            classifier: Memo::new(move |_| values.with(|values| values.classifier.clone())),
            values,
            path,
            raw_query,
            navigate: StoredValue::new_local(navigate),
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

    /// The period of the pages that count back from now; a calendar day chosen
    /// on the Daily page gives them their default.
    pub fn rolling_window(self) -> RollingWindow {
        match self.values.with(|values| values.period) {
            AnalysisPeriod::Rolling(window) => window,
            AnalysisPeriod::Day(_) => default_window_of_path(&self.path.get()),
        }
    }

    pub fn change(self, change: impl FnOnce(&mut AnalysisFilterValues)) {
        let mut values = self.values.get_untracked();
        change(&mut values);
        self.open(&format!("{}?{}", self.path.get_untracked(), values.to_query_string()), false);
    }

    /// Go to an address of this app as it is written. A click on a plain link
    /// decodes the path on its way to the address bar, which breaks `%`.
    pub fn open(self, address: &str, scroll: bool) {
        self.navigate.with_value(|navigate| navigate(address, NavigateOptions { scroll, ..Default::default() }));
    }

    /// Another Analysis page with the filters chosen so far; one without any keeps its own default period.
    pub fn address_with_filters(self, path: &str) -> String {
        let query = self.raw_query.get();
        if query.is_empty() { path.to_string() } else { format!("{path}?{query}") }
    }

    /// The history of a label over the period, classifier and zone shown here.
    pub fn label_history_address(self, label: &str) -> String {
        let mut values = self.values();
        values.period = AnalysisPeriod::Rolling(self.rolling_window());
        format!("{LABEL_HISTORY_PATH}{}?{}", encode_uri_component_pure(label), values.to_query_string())
    }

    /// The label whose history the address names. From the raw path, because a
    /// route parameter would not tell a broken escape from a label.
    pub fn label_of_history(self) -> Option<String> {
        label_in_history_path(&self.path.get())
    }
}

fn default_window_of_path(path: &str) -> RollingWindow {
    AnalysisPage::of_path(path).unwrap_or(AnalysisPage::Daily).default_window()
}

fn label_in_history_path(path: &str) -> Option<String> {
    let encoded = path.strip_prefix(LABEL_HISTORY_PATH)?;
    // `+` is a space only in a query.
    decode_query_component(&encoded.replace('+', "%2B")).filter(|label| !label.is_empty())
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

/// Changes the period in the address.
#[component]
pub fn WindowButton(filters: AnalysisFilters, window: RollingWindow) -> impl IntoView {
    let is_active = move || filters.rolling_window() == window;
    view! {
        <button
            type="button"
            class="btn-sm"
            class:active=is_active
            aria-pressed=move || is_active().to_string()
            on:click=move |_| filters.change(|values| values.period = AnalysisPeriod::Rolling(window))
        >{window.as_parameter()}</button>
    }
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
        ] {
            assert_eq!(AnalysisPage::of_path(path), Some(page), "{path}");
            assert_eq!(default_window_of_path(path), window, "{path}");
        }
        assert_eq!(AnalysisPage::of_path("/audio/d/call-0"), None);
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
