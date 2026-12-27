//! Whether a clip exists, and loading it once for both pictures.

use super::detection_record::DetectionRecordLoad;
use crate::audio::bindings::render_waveform_and_spectrogram;
use crate::audio::clip_failure::{find_clip_failure, ClipFailure};
use wasm_bindgen::{JsCast, JsValue};

const SPECTROGRAM_FFT_SIZE: u32 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClipAvailability {
    WaitingForRecord,
    /// Whether there is a clip is unknown; asking for it could show a wrong error.
    RecordNotLoaded,
    NoClip,
    Saved,
}

impl ClipAvailability {
    pub(super) fn of(record: &DetectionRecordLoad) -> Self {
        match record {
            DetectionRecordLoad::Loading => Self::WaitingForRecord,
            DetectionRecordLoad::Failed { .. } => Self::RecordNotLoaded,
            DetectionRecordLoad::Loaded(detection) if !detection.has_saved_clip() => Self::NoClip,
            // Tracks and transcripts are only offered here with audio.
            DetectionRecordLoad::Loaded(_) | DetectionRecordLoad::NotApplicable => Self::Saved,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ClipLoad {
    Loading,
    Drawn { summary: String },
    Failed(ClipFailure),
}

/// Decodes the clip and draws both canvases, which must be in the page.
pub(super) async fn load_and_draw_clip(waveform_id: &str, spectrogram_id: &str, audio_url: &str) -> ClipLoad {
    match draw_clip(waveform_id, spectrogram_id, audio_url).await {
        Ok(summary) => ClipLoad::Drawn { summary },
        // Without the server's reason; the address says more, as for the shared player.
        Err(reason) => ClipLoad::Failed(find_clip_failure(audio_url).await.unwrap_or(ClipFailure::LoadFailed { reason })),
    }
}

async fn draw_clip(waveform_id: &str, spectrogram_id: &str, audio_url: &str) -> Result<String, String> {
    // The binding cannot report this itself: it would throw outside its Result.
    if property(&js_sys::global(), "audioInterop").is_none() {
        return Err("the page's audio scripts are missing; reload the page".to_string());
    }
    let drawn = render_waveform_and_spectrogram(waveform_id, spectrogram_id, audio_url, SPECTROGRAM_FFT_SIZE)
        .await
        .map_err(|error| thrown_text(&error))?;
    let number = |name: &str| property(&drawn, name).and_then(|value| value.as_f64());
    match (number("duration_s"), number("sample_rate")) {
        (Some(duration_seconds), Some(sample_rate_hz)) => Ok(format!("{duration_seconds:.2}s · {sample_rate_hz} Hz")),
        // `{ok: false, error}`: a canvas is missing or was taken over by another clip.
        _ => Err(property(&drawn, "error").and_then(|error| error.as_string()).unwrap_or_else(|| "no picture".to_string())),
    }
}

fn property(target: &JsValue, name: &str) -> Option<JsValue> {
    js_sys::Reflect::get(target, &JsValue::from_str(name)).ok().filter(|value| !value.is_undefined())
}

fn thrown_text(error: &JsValue) -> String {
    match error.dyn_ref::<js_sys::Error>() {
        Some(error) => String::from(error.message()),
        None => format!("{error:?}"),
    }
}
