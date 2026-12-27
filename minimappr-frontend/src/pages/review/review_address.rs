//! `/review?call=<detection id>&uncertain=1&all=1`. The open call and the toggles stand in the
//! address, so a reload or a link shows the same.

use crate::api::ReviewQueueToggles;
use crate::url_encoding::{decode_query_component, encode_uri_component_pure};

pub const REVIEW_PATH: &str = "/review";
const CALL_PARAMETER: &str = "call";
const UNCERTAIN_PARAMETER: &str = "uncertain";
const ALL_SOUNDS_PARAMETER: &str = "all";
const SWITCHED_ON: &str = "1";

pub fn review_address(call_id: Option<&str>, toggles: ReviewQueueToggles) -> String {
    let parameters: Vec<String> = [
        call_id.map(|id| format!("{CALL_PARAMETER}={}", encode_uri_component_pure(id))),
        toggles.include_uncertain.then(|| format!("{UNCERTAIN_PARAMETER}={SWITCHED_ON}")),
        toggles.all_sounds.then(|| format!("{ALL_SOUNDS_PARAMETER}={SWITCHED_ON}")),
    ]
    .into_iter()
    .flatten()
    .collect();
    match parameters.as_slice() {
        [] => REVIEW_PATH.to_string(),
        parameters => format!("{REVIEW_PATH}?{}", parameters.join("&")),
    }
}

/// From the raw `use_location().search`; a decoded one would break an id with a "%".
pub fn read_review_query(query: &str) -> (Option<String>, ReviewQueueToggles) {
    let value_of = |name: &str| {
        query
            .trim_start_matches('?')
            .split('&')
            .filter_map(|pair| pair.split_once('='))
            .find(|(key, _)| *key == name)
            .and_then(|(_, value)| decode_query_component(value))
            .filter(|value| !value.is_empty())
    };
    let is_on = |name: &str| value_of(name).as_deref() == Some(SWITCHED_ON);
    let toggles = ReviewQueueToggles {
        include_uncertain: is_on(UNCERTAIN_PARAMETER),
        all_sounds: is_on(ALL_SOUNDS_PARAMETER),
    };
    (value_of(CALL_PARAMETER), toggles)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_and_the_toggles_survive_the_address() {
        for id in ["call-0", "p%41q", "barn/north #2 & 100%", "é+?"] {
            for (include_uncertain, all_sounds) in [(false, false), (true, false), (false, true), (true, true)] {
                let toggles = ReviewQueueToggles { include_uncertain, all_sounds };
                let address = review_address(Some(id), toggles);
                let query = address.strip_prefix(REVIEW_PATH).unwrap();
                assert_eq!(read_review_query(query), (Some(id.to_string()), toggles));
            }
        }
        assert_eq!(review_address(None, ReviewQueueToggles::default()), "/review");
        assert_eq!(read_review_query("?call=&uncertain=0&all"), (None, ReviewQueueToggles::default()));
    }
}
