//! What the page says while the model takes unusually long to load. Until it
//! has loaded nothing is identified, and silence would look like "no calls".

use super::field_configuration::MODEL_LOAD_IS_SLOW_AFTER_MILLISECONDS;

const MILLISECONDS_PER_SECOND: f64 = 1000.0;
const SECONDS_PER_MINUTE: u64 = 60;

/// `stage` as `field-birdnet-interop.js` names it.
pub fn slow_model_load_text(elapsed_milliseconds: f64, stage: Option<&str>) -> Option<String> {
    if elapsed_milliseconds < MODEL_LOAD_IS_SLOW_AFTER_MILLISECONDS {
        return None;
    }
    let seconds = (elapsed_milliseconds / MILLISECONDS_PER_SECOND) as u64;
    let elapsed = if seconds < SECONDS_PER_MINUTE { format!("{seconds} s") } else { format!("{} min", seconds / SECONDS_PER_MINUTE) };
    let doing = match stage {
        Some("downloading") => "It is still downloading.",
        Some("preparing") => "It has downloaded, and the browser is still preparing it.",
        _ => "It has not started to download.",
    };
    Some(format!("The model has been loading for {elapsed}, which is unusually long. {doing} This phone cannot identify sounds until it has loaded."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_slow_load_is_mentioned_with_how_long_and_what_it_is_doing() {
        assert_eq!(slow_model_load_text(MODEL_LOAD_IS_SLOW_AFTER_MILLISECONDS - 1.0, Some("downloading")), None);
        let downloading = slow_model_load_text(45_000.0, Some("downloading")).expect("slow");
        assert!(downloading.contains("45 s") && downloading.contains("still downloading"), "{downloading}");
        let preparing = slow_model_load_text(150_000.0, Some("preparing")).expect("slow");
        assert!(preparing.contains("2 min") && preparing.contains("still preparing"), "{preparing}");
        let not_started = slow_model_load_text(150_000.0, None).expect("slow");
        assert!(not_started.contains("not started") && not_started.contains("cannot identify"), "{not_started}");
    }
}
