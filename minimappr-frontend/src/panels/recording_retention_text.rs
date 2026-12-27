//! What happens to recordings with age, in words, from the server's own numbers.

use crate::state::ConfigSnapshot;

fn days(count: f64) -> String {
    format!("{count} {}", if count == 1.0 { "day" } else { "days" })
}

pub fn recording_retention_text(config: &ConfigSnapshot) -> String {
    let recordings = match (config.object_recording_rendered_retention_days, config.object_recording_raw_retention_days) {
        (Some(whole), Some(raw)) if raw < whole => {
            format!("Recordings are deleted {} after they end, and their raw audio after {}.", days(whole), days(raw))
        }
        (Some(whole), Some(_)) => format!("Recordings are deleted {} after they end.", days(whole)),
        _ => "This server does not say how long it keeps recordings.".to_string(),
    };
    let calibration = match config.calibration_bundle_retention_days {
        Some(kept) if kept > 0.0 => format!("Calibration recordings are deleted {} after they end.", days(kept)),
        Some(_) => "Calibration recordings are kept until you delete them.".to_string(),
        None => "This server does not say how long it keeps calibration recordings.".to_string(),
    };
    format!("{recordings} {calibration}")
}
