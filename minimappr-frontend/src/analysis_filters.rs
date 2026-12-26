//! The filters of the Analysis pages as they stand in the address:
//! `?window=7d&classifier=BirdNET&tz=America%2FChicago&basis=corrected&label=…`,
//! with `day=2026-11-01` in place of `window` for one calendar day, and
//! `start=…&end=…` beside either for the part of it a count covered.
//!
//! Give the parser the raw `use_location().search`. `use_query_map()` decodes
//! twice, which breaks a label with a `%`.

// The packages that follow 0E use the rest of this module; remove when they have.
#![allow(dead_code)]

use crate::url_encoding::{decode_query_component, encode_uri_component_pure};

const WINDOW_PARAMETER: &str = "window";
const DAY_PARAMETER: &str = "day";
const CLASSIFIER_PARAMETER: &str = "classifier";
const TIME_ZONE_PARAMETER: &str = "tz";
const BASIS_PARAMETER: &str = "basis";
const LABEL_PARAMETER: &str = "label";
const START_PARAMETER: &str = "start";
const END_PARAMETER: &str = "end";

/// A period that ends now; the `window` values the server accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollingWindow {
    OneHour,
    OneDay,
    SevenDays,
    ThirtyDays,
    OneYear,
}

impl RollingWindow {
    pub const ALL: [Self; 5] = [Self::OneHour, Self::OneDay, Self::SevenDays, Self::ThirtyDays, Self::OneYear];

    pub fn as_parameter(self) -> &'static str {
        match self {
            Self::OneHour => "1h",
            Self::OneDay => "24h",
            Self::SevenDays => "7d",
            Self::ThirtyDays => "30d",
            Self::OneYear => "365d",
        }
    }

    /// "Last 7 days"
    pub fn as_text(self) -> &'static str {
        match self {
            Self::OneHour => "Last hour",
            Self::OneDay => "Last 24 hours",
            Self::SevenDays => "Last 7 days",
            Self::ThirtyDays => "Last 30 days",
            Self::OneYear => "Last 365 days",
        }
    }

    fn from_parameter(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|window| window.as_parameter() == value)
    }
}

/// A date that exists, in the time zone of the filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CalendarDay {
    year: u16,
    month: u8,
    day: u8,
}

impl CalendarDay {
    pub fn new(year: u16, month: u8, day: u8) -> Option<Self> {
        let is_leap_year = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
        let days_in_month = match month {
            2 if is_leap_year => 29,
            2 => 28,
            4 | 6 | 9 | 11 => 30,
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            _ => return None,
        };
        ((1..=9_999).contains(&year) && (1..=days_in_month).contains(&day)).then_some(Self { year, month, day })
    }

    /// `YYYY-MM-DD`, exactly.
    pub fn from_iso(value: &str) -> Option<Self> {
        let has_iso_shape = value.len() == 10
            && value.bytes().enumerate().all(|(index, byte)| match index {
                4 | 7 => byte == b'-',
                _ => byte.is_ascii_digit(),
            });
        if !has_iso_shape {
            return None;
        }
        Self::new(value[..4].parse().ok()?, value[5..7].parse().ok()?, value[8..].parse().ok()?)
    }

    pub fn next(self) -> Option<Self> {
        Self::new(self.year, self.month, self.day + 1)
            .or_else(|| Self::new(self.year, self.month + 1, 1))
            .or_else(|| Self::new(self.year + 1, 1, 1))
    }

    pub fn previous(self) -> Option<Self> {
        if self.day > 1 {
            return Self::new(self.year, self.month, self.day - 1);
        }
        let (year, month) = if self.month > 1 { (self.year, self.month - 1) } else { (self.year - 1, 12) };
        (28..=31).rev().find_map(|day| Self::new(year, month, day))
    }

    pub fn as_iso(self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalysisPeriod {
    Rolling(RollingWindow),
    Day(CalendarDay),
}

/// `[start, end)` as the server wrote them, with their UTC offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimeSpan {
    pub start: String,
    pub end: String,
}

/// Which label a call counts under.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CountBasis {
    /// A person's label where there is one, else the model's; rejected calls left out.
    #[default]
    Corrected,
    Model,
    /// Only calls a person confirmed or corrected.
    Confirmed,
}

impl CountBasis {
    pub const ALL: [Self; 3] = [Self::Corrected, Self::Model, Self::Confirmed];

    pub fn as_parameter(self) -> &'static str {
        match self {
            Self::Corrected => "corrected",
            Self::Model => "model",
            Self::Confirmed => "confirmed",
        }
    }

    fn from_parameter(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|basis| basis.as_parameter() == value)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnalysisFilterValues {
    pub period: AnalysisPeriod,
    /// `None` = all classifiers.
    pub classifier: Option<String>,
    /// IANA name; `None` = the browser's (`browser_time_zone`).
    pub time_zone: Option<String>,
    pub basis: CountBasis,
    pub label: Option<String>,
    /// The part of the period to list, such as one hour of the Daily page.
    pub time_span: Option<TimeSpan>,
}

impl AnalysisFilterValues {
    /// Pages open with different periods, so the default is the page's.
    pub fn with_default_window(window: RollingWindow) -> Self {
        Self {
            period: AnalysisPeriod::Rolling(window),
            classifier: None,
            time_zone: None,
            basis: CountBasis::default(),
            label: None,
            time_span: None,
        }
    }

    /// Unknown parameters are ignored; a missing or unusable value gives the
    /// default (`unreadable_address_parts` names the unusable). A valid `day` wins over `window`.
    pub fn from_query_string(query: &str, default_window: RollingWindow) -> Self {
        let mut filters = Self::with_default_window(default_window);
        let value_of = |name: &str| {
            raw_value_of(query, name).and_then(decode_query_component).filter(|value| !value.trim().is_empty())
        };
        let day = value_of(DAY_PARAMETER).and_then(|value| CalendarDay::from_iso(&value));
        let window = value_of(WINDOW_PARAMETER).and_then(|value| RollingWindow::from_parameter(&value));
        if let Some(period) = day.map(AnalysisPeriod::Day).or(window.map(AnalysisPeriod::Rolling)) {
            filters.period = period;
        }
        filters.classifier = value_of(CLASSIFIER_PARAMETER);
        filters.time_zone = value_of(TIME_ZONE_PARAMETER);
        filters.basis = value_of(BASIS_PARAMETER)
            .and_then(|value| CountBasis::from_parameter(&value))
            .unwrap_or_default();
        filters.label = value_of(LABEL_PARAMETER);
        filters.time_span = value_of(START_PARAMETER)
            .zip(value_of(END_PARAMETER))
            .map(|(start, end)| TimeSpan { start, end });
        filters
    }

    /// Without the leading `?`. The period and basis are always written, so a
    /// link means the same on a page with another default.
    pub fn to_query_string(&self) -> String {
        let (period_parameter, period) = match self.period {
            AnalysisPeriod::Rolling(window) => (WINDOW_PARAMETER, window.as_parameter().to_string()),
            AnalysisPeriod::Day(day) => (DAY_PARAMETER, day.as_iso()),
        };
        let parameters = [
            (period_parameter, Some(period)),
            (CLASSIFIER_PARAMETER, self.classifier.clone()),
            (TIME_ZONE_PARAMETER, self.time_zone.clone()),
            (BASIS_PARAMETER, Some(self.basis.as_parameter().to_string())),
            (LABEL_PARAMETER, self.label.clone()),
            (START_PARAMETER, self.time_span.as_ref().map(|span| span.start.clone())),
            (END_PARAMETER, self.time_span.as_ref().map(|span| span.end.clone())),
        ];
        parameters
            .into_iter()
            .filter_map(|(name, value)| value.map(|value| format!("{name}={}", encode_uri_component_pure(&value))))
            .collect::<Vec<_>>()
            .join("&")
    }
}

fn raw_value_of<'query>(query: &'query str, name: &str) -> Option<&'query str> {
    query
        .trim_start_matches('?')
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find_map(|(key, value)| (key == name).then_some(value))
}

/// The filters in the address that `from_query_string` cannot use, as written:
/// `label=%zz`, `window=9y`, a `start` without an `end`. An empty value asks for nothing.
pub fn unreadable_address_parts(query: &str) -> Vec<String> {
    let value_of = |name| raw_value_of(query, name).map(decode_query_component);
    let is_usable = |name: &str, value: &str| match name {
        WINDOW_PARAMETER => RollingWindow::from_parameter(value).is_some(),
        DAY_PARAMETER => CalendarDay::from_iso(value).is_some(),
        BASIS_PARAMETER => CountBasis::from_parameter(value).is_some(),
        START_PARAMETER | END_PARAMETER => [START_PARAMETER, END_PARAMETER]
            .into_iter()
            .all(|name| value_of(name).flatten().is_some_and(|value| !value.trim().is_empty())),
        _ => true,
    };
    [
        WINDOW_PARAMETER, DAY_PARAMETER, CLASSIFIER_PARAMETER, TIME_ZONE_PARAMETER, BASIS_PARAMETER, LABEL_PARAMETER,
        START_PARAMETER, END_PARAMETER,
    ]
    .into_iter()
    .filter(|name| match value_of(name) {
        None => false,
        Some(None) => true,
        Some(Some(value)) => !value.trim().is_empty() && !is_usable(name, &value),
    })
    .filter_map(|name| raw_value_of(query, name).map(|value| format!("{name}={value}")))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(query: &str) -> AnalysisFilterValues {
        AnalysisFilterValues::from_query_string(query, RollingWindow::ThirtyDays)
    }

    #[test]
    fn filters_survive_the_address_for_awkward_labels() {
        let labels = [
            "American Robin", "AC/DC", "St. Vincent Amazon", "100% sure", "%41", "Salt & Pepper", "Cooper's Hawk",
            "a+b=c?#d", "Pájaro 鳥",
        ];
        for label in labels {
            for period in [
                AnalysisPeriod::Rolling(RollingWindow::SevenDays),
                AnalysisPeriod::Day(CalendarDay::new(2026, 11, 1).unwrap()),
            ] {
                let filters = AnalysisFilterValues {
                    period,
                    classifier: Some("BirdNET v3 & co".to_string()),
                    time_zone: Some("America/Chicago".to_string()),
                    basis: CountBasis::Confirmed,
                    label: Some(label.to_string()),
                    time_span: Some(TimeSpan {
                        start: "2026-12-02T23:00:00+05:30".to_string(),
                        end: "2026-12-03T00:00:00+05:30".to_string(),
                    }),
                };
                assert_eq!(parse(&filters.to_query_string()), filters);
                assert_eq!(parse(&format!("?{}", filters.to_query_string())), filters);
            }
        }
    }

    #[test]
    fn the_address_format_is_fixed() {
        let mut filters = AnalysisFilterValues::with_default_window(RollingWindow::OneDay);
        assert_eq!(filters.to_query_string(), "window=24h&basis=corrected");
        filters.period = AnalysisPeriod::Day(CalendarDay::new(2026, 3, 8).unwrap());
        filters.time_zone = Some("America/Chicago".to_string());
        filters.label = Some("American Robin".to_string());
        assert_eq!(
            filters.to_query_string(),
            "day=2026-03-08&tz=America%2FChicago&basis=corrected&label=American%20Robin"
        );
    }

    #[test]
    fn missing_unknown_and_broken_parameters_give_the_default() {
        let default = AnalysisFilterValues::with_default_window(RollingWindow::ThirtyDays);
        for query in [
            "", "?", "&&=&", "window", "window=9y&basis=guess&extra=1", "day=2026-02-30", "day=2026-2-3",
            "day=%F0%9F%90%A6aaaaaa", "label=%zz&classifier=%", "label=%FF&tz=", "classifier=%20",
            "start=2026-11-01T00:00:00-05:00", "start=&end=2026-11-02",
        ] {
            assert_eq!(parse(query), default, "{query}");
        }
        assert_eq!(parse("day=2026-13-01&window=7d").period, AnalysisPeriod::Rolling(RollingWindow::SevenDays));
        assert_eq!(parse("label=Song+Sparrow").label.as_deref(), Some("Song Sparrow"));
    }

    #[test]
    fn what_cannot_be_read_is_named_as_written() {
        for (query, parts) in [
            ("?label=%zz&window=7d", vec!["label=%zz"]),
            ("window=9y&basis=guess&tz=%zz", vec!["window=9y", "tz=%zz", "basis=guess"]),
            ("day=2026-02-30&classifier=%", vec!["day=2026-02-30", "classifier=%"]),
            ("start=2026-11-01", vec!["start=2026-11-01"]),
            ("start=&end=2026-11-02", vec!["end=2026-11-02"]),
            ("start=%zz&end=2026-11-02", vec!["start=%zz", "end=2026-11-02"]),
            ("start=a%2B1&end=b&label=100%25&window=30d&basis=model&day=2026-11-01", vec![]),
            ("label=&start=&end=&tz=%20&extra=%zz&window", vec![]),
        ] {
            assert_eq!(unreadable_address_parts(query), parts, "{query}");
        }
    }

    #[test]
    fn a_calendar_day_must_exist() {
        assert!(CalendarDay::new(2024, 2, 29).is_some());
        assert!(CalendarDay::new(2026, 2, 29).is_none());
        assert!(CalendarDay::new(2100, 2, 29).is_none());
        assert!(CalendarDay::from_iso("+026-01-01").is_none());
    }

    #[test]
    fn days_follow_each_other_across_months_and_years() {
        for (day, next) in [
            ("2026-06-09", "2026-06-10"), ("2026-04-30", "2026-05-01"), ("2024-02-28", "2024-02-29"),
            ("2026-02-28", "2026-03-01"), ("2026-12-31", "2027-01-01"),
        ] {
            let (day, next) = (CalendarDay::from_iso(day).unwrap(), CalendarDay::from_iso(next).unwrap());
            assert_eq!((day.next(), next.previous()), (Some(next), Some(day)));
        }
        assert_eq!(CalendarDay::new(9_999, 12, 31).unwrap().next(), None);
        assert_eq!(CalendarDay::new(1, 1, 1).unwrap().previous(), None);
    }
}
