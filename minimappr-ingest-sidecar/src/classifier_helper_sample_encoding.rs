//! Sample-encoding negotiation with the classifier helper (use-case plan 4E;
//! Python twin `minimappr/sidecar_classifier_helper_sample_encoding.py`, shared
//! fixture `tests/fixtures/classifier_helper_sample_encoding_cases.json`).
//!
//! A `pcm16le` render goes out exactly as before (`pcm16le_b64`, no probe).
//! Before the first non-`pcm16le` render on a helper process the sidecar sends
//! `{request_id, capabilities_query: true}`. A 4E helper answers
//! `{request_id, sample_encodings: [...]}`; a pre-4E helper has no such
//! request and answers `{request_id, error}` (it finds no `sample_rate_hz`),
//! which reads as "pcm16le only". The answer is cached per helper process.
//! A render the helper cannot read is converted to the legacy pcm16le bytes,
//! i.e. exactly what a flag-off render would have sent.

use std::borrow::Cow;

use minimappr_core::pcm_sample_codec::PcmSampleEncoding;
use serde::{Deserialize, Serialize};

use crate::dsp_render_output::classifier_render_sample_encoding::classifier_render_as_legacy_pcm16le;

#[derive(Debug, Serialize)]
pub(super) struct ClassifierHelperCapabilitiesQuery {
    pub request_id: u64,
    pub capabilities_query: bool,
}

impl ClassifierHelperCapabilitiesQuery {
    pub fn new(request_id: u64) -> Self {
        Self {
            request_id,
            capabilities_query: true,
        }
    }
}

#[derive(Debug, Deserialize)]
struct ClassifierHelperCapabilitiesResponse {
    request_id: u64,
    #[serde(default)]
    sample_encodings: Option<Vec<String>>,
}

/// Encodings a helper process reads besides the implicit `pcm16le`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassifierHelperSampleEncodingSupport {
    additional_encodings: Vec<PcmSampleEncoding>,
}

impl ClassifierHelperSampleEncodingSupport {
    pub fn reads(&self, encoding: PcmSampleEncoding) -> bool {
        encoding == PcmSampleEncoding::Pcm16Le || self.additional_encodings.contains(&encoding)
    }
}

/// Reads the helper's answer to a capabilities query. Unknown encoding names
/// are skipped (a newer helper may list encodings this sidecar never sends).
pub fn parse_capabilities_response(
    request_id: u64,
    response_line: &str,
) -> Result<ClassifierHelperSampleEncodingSupport, String> {
    let response: ClassifierHelperCapabilitiesResponse = serde_json::from_str(response_line.trim())
        .map_err(|error| format!("invalid classifier capabilities response: {error}"))?;
    if response.request_id != request_id {
        return Err(format!(
            "classifier capabilities response id mismatch: expected {request_id}, got {}",
            response.request_id
        ));
    }
    let additional_encodings = response
        .sample_encodings
        .unwrap_or_default()
        .iter()
        .filter_map(|name| PcmSampleEncoding::from_wire_name(name).ok())
        .filter(|encoding| *encoding != PcmSampleEncoding::Pcm16Le)
        .collect();
    Ok(ClassifierHelperSampleEncodingSupport {
        additional_encodings,
    })
}

/// Render audio as it goes on the helper wire.
#[derive(Debug, PartialEq)]
pub struct ClassifierHelperWireAudio<'a> {
    pub encoding: PcmSampleEncoding,
    pub bytes: Cow<'a, [u8]>,
}

/// The render as the helper can read it (`support` = `None` only for a
/// `pcm16le` render, which needs no probe).
pub fn classifier_helper_wire_audio<'a>(
    render_bytes: &'a [u8],
    render_encoding: PcmSampleEncoding,
    support: Option<&ClassifierHelperSampleEncodingSupport>,
) -> Result<ClassifierHelperWireAudio<'a>, String> {
    let helper_reads_render = render_encoding == PcmSampleEncoding::Pcm16Le
        || support.is_some_and(|support| support.reads(render_encoding));
    if helper_reads_render {
        return Ok(ClassifierHelperWireAudio {
            encoding: render_encoding,
            bytes: Cow::Borrowed(render_bytes),
        });
    }
    let legacy_bytes =
        classifier_render_as_legacy_pcm16le(render_bytes, render_encoding).map_err(|error| {
            format!("classifier render cannot be converted for the helper: {error}")
        })?;
    Ok(ClassifierHelperWireAudio {
        encoding: PcmSampleEncoding::Pcm16Le,
        bytes: Cow::Owned(legacy_bytes),
    })
}

#[cfg(test)]
#[path = "classifier_helper_sample_encoding_tests.rs"]
mod tests;
