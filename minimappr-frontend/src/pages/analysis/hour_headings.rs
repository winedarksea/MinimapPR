//! Words for the hour buckets of the Daily page, from the server's local start
//! times ("2026-11-01T01:00:00-05:00").

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HourHeading {
    /// "01", or "01:30" where the clock changes by half an hour.
    pub clock: String,
    /// "−05:00", only where another heading reads the same on the clock.
    pub offset: Option<String>,
    /// "2026-11-01 01:00 −05:00"
    pub full: String,
}

pub fn hour_headings(bucket_starts: &[String]) -> Vec<HourHeading> {
    let clocks: Vec<String> = bucket_starts.iter().map(|start| clock_text(start)).collect();
    bucket_starts
        .iter()
        .zip(&clocks)
        .map(|(start, clock)| {
            let offset = offset_text(start);
            let is_repeated = clocks.iter().filter(|other| *other == clock).count() > 1;
            HourHeading {
                clock: clock.clone(),
                full: format!("{} {offset}", date_and_minute(start)),
                offset: is_repeated.then_some(offset),
            }
        })
        .collect()
}

/// "2026-11-01 01:00"
pub fn date_and_minute(start: &str) -> String {
    start.get(..16).unwrap_or(start).replacen('T', " ", 1)
}

fn clock_text(start: &str) -> String {
    match (start.get(11..13), start.get(14..16)) {
        (Some(hour), Some("00")) => hour.to_string(),
        (Some(hour), Some(minute)) => format!("{hour}:{minute}"),
        _ => "--".to_string(),
    }
}

fn offset_text(start: &str) -> String {
    start.get(19..).unwrap_or_default().replacen('-', "−", 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn short_texts(starts: &[&str]) -> Vec<String> {
        let starts: Vec<String> = starts.iter().map(|start| start.to_string()).collect();
        hour_headings(&starts)
            .into_iter()
            .map(|heading| heading.clock + heading.offset.as_deref().unwrap_or_default())
            .collect()
    }

    #[test]
    fn only_repeated_hours_carry_their_offset() {
        let starts = [
            "2026-11-01T00:00:00-05:00", "2026-11-01T01:00:00-05:00", "2026-11-01T01:00:00-06:00",
            "2026-11-01T02:00:00-06:00",
        ];
        assert_eq!(short_texts(&starts), ["00", "01−05:00", "01−06:00", "02"]);
    }

    #[test]
    fn a_half_hour_change_shows_minutes() {
        let starts = ["2026-04-05T01:00:00+11:00", "2026-04-05T01:30:00+10:30", "2026-04-05T02:00:00+10:30"];
        assert_eq!(short_texts(&starts), ["01", "01:30", "02"]);
    }

    #[test]
    fn the_full_text_names_date_and_offset() {
        let headings = hour_headings(&["2026-12-02T08:00:00-06:00".to_string(), "bad".to_string()]);
        assert_eq!(headings[0].full, "2026-12-02 08:00 −06:00");
        assert_eq!(headings[1].clock, "--");
    }
}
