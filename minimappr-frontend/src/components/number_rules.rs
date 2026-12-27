//! What a typed number has to be before a form may send it.

/// Above this, whole numbers no longer survive the trip through JSON in a browser.
const LARGEST_EXACT_WHOLE_NUMBER: f64 = 9_007_199_254_740_991.0;
/// Limit of every whole-number setting; `LARGEST_WHOLE_SETTING` of the server's
/// `config_patch_field_rules.py`.
const LARGEST_WHOLE_SETTING: f64 = u32::MAX as f64;

/// Limits are those the server enforces: the form must not refuse what the server accepts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NumberRules {
    may_be_blank: bool,
    whole: bool,
    at_least: Option<f64>,
    above: Option<f64>,
    at_most: Option<f64>,
}

impl NumberRules {
    pub const fn required() -> Self {
        Self { may_be_blank: false, whole: false, at_least: None, above: None, at_most: None }
    }

    /// Blank is a value of its own ("not set") and is sent as null.
    pub const fn optional() -> Self {
        Self { may_be_blank: true, ..Self::required() }
    }

    pub const fn whole(self) -> Self {
        Self { whole: true, ..self }
    }

    pub const fn at_least(self, limit: f64) -> Self {
        Self { at_least: Some(limit), ..self }
    }

    pub const fn above(self, limit: f64) -> Self {
        Self { above: Some(limit), ..self }
    }

    pub const fn at_most(self, limit: f64) -> Self {
        Self { at_most: Some(limit), ..self }
    }

    pub const fn between(self, low: f64, high: f64) -> Self {
        Self { at_least: Some(low), at_most: Some(high), ..self }
    }

    /// Phones offer a number pad without a minus sign for these.
    pub fn is_never_negative(&self) -> bool {
        [self.at_least, self.above].into_iter().flatten().any(|limit| limit >= 0.0)
    }

    /// The number, `None` for an allowed blank, or what is wrong with the text.
    pub fn parse(&self, text: &str) -> Result<Option<f64>, String> {
        let text = text.trim();
        if text.is_empty() {
            return if self.may_be_blank { Ok(None) } else { Err("enter a number".to_string()) };
        }
        let number = text.parse::<f64>().map_err(|_| {
            if text.contains(',') { "is not a number; use a point, as in 41.8" } else { "is not a number" }.to_string()
        })?;
        // Rust reads "nan" and "inf" as numbers, and "1e999" as infinity.
        if number.is_nan() || text.trim_start_matches(['+', '-']).starts_with(['i', 'I']) {
            return Err("is not a number".to_string());
        }
        if number.is_infinite() || (self.whole && number.abs() > LARGEST_WHOLE_SETTING) {
            return Err("is too large".to_string());
        }
        if self.whole && number.fract() != 0.0 {
            return Err("must be a whole number".to_string());
        }
        self.check_limits(number)?;
        Ok(Some(number))
    }

    fn check_limits(&self, number: f64) -> Result<(), String> {
        let is_low = self.at_least.is_some_and(|limit| number < limit)
            || self.above.is_some_and(|limit| number <= limit);
        let is_high = self.at_most.is_some_and(|limit| number > limit);
        if !is_low && !is_high {
            return Ok(());
        }
        Err(match (self.at_least, self.above, self.at_most) {
            (Some(low), _, Some(high)) => format!("must be between {low} and {high}"),
            (Some(low), _, None) => format!("must be {low} or more"),
            (None, Some(low), None) => format!("must be more than {low}"),
            (None, Some(low), Some(high)) => format!("must be more than {low} and at most {high}"),
            (None, None, _) => format!("must be {} or less", self.at_most.unwrap_or_default()),
        })
    }
}

/// A number for a request body. Whole numbers are written without ".0": some
/// server fields are integers.
pub fn json_number(number: f64) -> serde_json::Value {
    if number.fract() == 0.0 && number.abs() <= LARGEST_EXACT_WHOLE_NUMBER {
        serde_json::Value::from(number as i64)
    } else {
        serde_json::Value::from(number)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_whole_number_rule_has_an_upper_limit() {
        for rules in [NumberRules::required().whole(), NumberRules::optional().at_least(1.0).whole()] {
            assert_eq!(rules.parse("4294967295"), Ok(Some(4_294_967_295.0)));
            assert_eq!(rules.parse("5000000000"), Err("is too large".to_string()));
        }
    }

    #[test]
    fn typed_numbers_are_read_exactly() {
        let any = NumberRules::required();
        for (text, number) in [("0", 0.0), ("-0.5", -0.5), ("41.80", 41.8), (" 7 ", 7.0), (".5", 0.5), ("1e3", 1000.0)] {
            assert_eq!(any.parse(text), Ok(Some(number)), "{text}");
        }
        assert_eq!(json_number(0.0).to_string(), "0");
        assert_eq!(json_number(-0.5).to_string(), "-0.5");
        assert_eq!(json_number(41.80).to_string(), "41.8");
        assert_eq!(json_number(2_592_000.0).to_string(), "2592000");
    }

    #[test]
    fn nothing_else_becomes_a_number() {
        for rules in [NumberRules::required(), NumberRules::optional()] {
            for text in ["abc", "-", "+", ".", "1e999", "-1e999", "nan", "NaN", "inf", "-Infinity", "1 2", "41,80", "0x10", "1e"] {
                assert!(rules.parse(text).is_err(), "{text}");
            }
        }
        assert!(NumberRules::required().parse("41,80").unwrap_err().contains("point"));
        assert_eq!(NumberRules::required().parse("1e999").unwrap_err(), "is too large");
        assert_eq!(NumberRules::required().parse("-inf").unwrap_err(), "is not a number");
    }

    #[test]
    fn blank_is_never_zero() {
        for blank in ["", "   "] {
            assert!(NumberRules::required().parse(blank).is_err());
            assert_eq!(NumberRules::optional().parse(blank), Ok(None));
        }
        assert_eq!(NumberRules::optional().parse("0"), Ok(Some(0.0)));
    }

    #[test]
    fn limits_say_what_is_allowed() {
        let latitude = NumberRules::required().between(-90.0, 90.0);
        assert_eq!(latitude.parse("-90"), Ok(Some(-90.0)));
        assert_eq!(latitude.parse("90.1").unwrap_err(), "must be between -90 and 90");
        assert_eq!(NumberRules::required().above(0.0).parse("0").unwrap_err(), "must be more than 0");
        assert_eq!(NumberRules::required().at_least(0.0).parse("-1").unwrap_err(), "must be 0 or more");
        let days = NumberRules::required().above(0.0).at_most(36_500.0);
        assert_eq!(days.parse("36500"), Ok(Some(36_500.0)));
        assert_eq!(days.parse("99999999").unwrap_err(), "must be more than 0 and at most 36500");
        let port = NumberRules::required().whole().between(1.0, 65_535.0);
        assert_eq!(port.parse("1883"), Ok(Some(1883.0)));
        assert_eq!(port.parse("80.5").unwrap_err(), "must be a whole number");
        assert!(!latitude.is_never_negative() && port.is_never_negative());
    }
}
