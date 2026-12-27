//! The period of the Analysis pages as a request and as words. Every page but
//! Daily asks with it, so a count and the list it opens cover the same time.

use crate::analysis_filters::{AnalysisFilterValues, AnalysisPeriod, TimeSpan};
use crate::pages::analysis::hour_headings::instant_text;
use crate::url_encoding::encode_uri_component_pure;

/// "window=7d", or "start=…&end=…" for a day or a part of one. A bare date is
/// midnight in the zone sent beside it.
pub fn period_request_parameters(values: &AnalysisFilterValues) -> String {
    let span = match (&values.time_span, values.period) {
        (Some(span), _) => span.clone(),
        (None, AnalysisPeriod::Rolling(window)) => return format!("window={}", window.as_parameter()),
        (None, AnalysisPeriod::Day(day)) => TimeSpan {
            start: day.as_iso(),
            // The last day there is has none after it; the server refuses the empty end.
            end: day.next().map(|next| next.as_iso()).unwrap_or_default(),
        },
    };
    // An offset has a `+`, which unencoded would arrive as a space.
    format!("start={}&end={}", encode_uri_component_pure(&span.start), encode_uri_component_pure(&span.end))
}

/// "Last 7 days", "2026-11-01" or "2026-11-01 01:00 −05:00 to 2026-11-01 01:00 −06:00"
pub fn period_text(values: &AnalysisFilterValues) -> String {
    match (&values.time_span, values.period) {
        (Some(span), _) => format!("{} to {}", instant_text(&span.start), instant_text(&span.end)),
        (None, AnalysisPeriod::Rolling(window)) => window.as_text().to_string(),
        (None, AnalysisPeriod::Day(day)) => day.as_iso(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis_filters::{CalendarDay, RollingWindow};

    #[test]
    fn the_request_and_the_words_name_the_same_period() {
        let mut values = AnalysisFilterValues::with_default_window(RollingWindow::SevenDays);
        assert_eq!((period_request_parameters(&values), period_text(&values)), ("window=7d".into(), "Last 7 days".into()));

        values.period = AnalysisPeriod::Day(CalendarDay::new(2026, 10, 31).unwrap());
        assert_eq!(period_request_parameters(&values), "start=2026-10-31&end=2026-11-01");
        assert_eq!(period_text(&values), "2026-10-31");

        values.time_span = Some(TimeSpan {
            start: "2026-12-02T23:00:00+05:30".to_string(),
            end: "2026-12-03T00:00:00+05:30".to_string(),
        });
        assert_eq!(
            period_request_parameters(&values),
            "start=2026-12-02T23%3A00%3A00%2B05%3A30&end=2026-12-03T00%3A00%3A00%2B05%3A30"
        );
        assert_eq!(period_text(&values), "2026-12-02 23:00 +05:30 to 2026-12-03 00:00 +05:30");
    }
}
