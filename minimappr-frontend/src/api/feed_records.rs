//! Reads the answer of a feed. One odd record must not hide the good ones, nor
//! may it be left out in silence.

use crate::state::entities::{BirdEntity, BirdEntityListResponse};
use crate::state::feed_health::FeedAnswer;
use serde::de::DeserializeOwned;
use serde_json::Value;

fn unreadable(error: serde_json::Error) -> String {
    format!("unreadable answer: {error}")
}

/// An answer that is one record.
pub(super) fn read_record<T: DeserializeOwned>(text: &str) -> Result<FeedAnswer<T>, String> {
    serde_json::from_str(text).map(FeedAnswer::one_record).map_err(unreadable)
}

pub(super) fn read_records<T: DeserializeOwned>(text: &str) -> Result<FeedAnswer<Vec<T>>, String> {
    read_each(serde_json::from_str::<Vec<Value>>(text).map_err(unreadable)?)
}

/// With whether Field Mode birds are reported at all.
pub(super) fn read_bird_entities(text: &str) -> Result<FeedAnswer<(bool, Vec<BirdEntity>)>, String> {
    let listing: BirdEntityListResponse = serde_json::from_str(text).map_err(unreadable)?;
    let birds = read_each(listing.entities)?;
    Ok(FeedAnswer {
        data: (listing.enabled, birds.data),
        record_count: birds.record_count,
        unreadable_record_count: birds.unreadable_record_count,
    })
}

/// An answer without one readable record is a failure: shown as an empty list it would read "none".
fn read_each<T: DeserializeOwned>(records: Vec<Value>) -> Result<FeedAnswer<Vec<T>>, String> {
    let record_count = records.len();
    let readable: Vec<T> = records
        .into_iter()
        .filter_map(|record| {
            serde_json::from_value(record)
                .map_err(|error| log::warn!("{} left out: {error}", std::any::type_name::<T>()))
                .ok()
        })
        .collect();
    if record_count > 0 && readable.is_empty() {
        return Err(format!("none of its {record_count} records could be read"));
    }
    Ok(FeedAnswer { record_count, unreadable_record_count: record_count - readable.len(), data: readable })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{Detection, Track};

    #[test]
    fn one_odd_record_leaves_the_good_ones_and_is_counted() {
        let answer = read_records::<Detection>(
            r#"[{"id":"a"},{"id":"b","contributors":null},{"id":"c","position_m":[1.0,null,2.0]},
                {"id":"d","contributors":[{"node_id":"creek"}]},{"id":"e"}]"#,
        )
        .unwrap();
        let ids: Vec<_> = answer.data.iter().map(|call| call.event_id.as_str()).collect();
        assert_eq!((ids, answer.record_count, answer.unreadable_record_count), (vec!["a", "e"], 5, 3));
        let tracks = read_records::<Track>(r#"[{"id":"t"},{"id":"u","position_covariance_m2":[[null]]}]"#).unwrap();
        assert_eq!((tracks.data.len(), tracks.unreadable_record_count), (1, 1));
    }

    #[test]
    fn only_an_empty_answer_is_an_empty_list() {
        assert_eq!(read_records::<Track>("[]").unwrap().data, vec![]);
        assert!(read_records::<Track>(r#"[{"label":"no id"}]"#).unwrap_err().contains("none of its 1 records"));
        assert!(read_records::<Track>(r#"{"detail":"x"}"#).is_err());
    }

    #[test]
    fn one_odd_bird_leaves_the_others() {
        let bird = r#"{"id":"b","state":"heard_nearby","species_top_label":"Robin","species_top_probability":0.8,
            "first_heard_ns":1,"last_heard_ns":2,"last_pulse_ns":2}"#;
        let answer = read_bird_entities(&format!(r#"{{"enabled":true,"entities":[{bird},{{"id":"odd"}}]}}"#)).unwrap();
        assert!(answer.data.0);
        assert_eq!((answer.data.1.len(), answer.unreadable_record_count), (1, 1));
    }
}
