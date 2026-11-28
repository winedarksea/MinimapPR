//! Classifier helper protocol v2 wire shape (sidecar <->
//! `minimappr/sidecar_classifier_helper.py`, Python twin
//! `minimappr/sidecar_classifier_helper_protocol.py`; shared fixture
//! `tests/fixtures/classifier_helper_protocol_cases.json`).
//!
//! v1 request: `{request_id, pcm16le_b64, sample_rate_hz}`; v1 response:
//! `{request_id, label, label_confidence, scores, features}` or `{request_id, error}`.
//!
//! v2 adds optional request fields (score pooling, per-segment rows, what the
//! clip is) and optional response fields (pooling actually applied, segment
//! rows with their times). Negotiation per request: the sidecar sends the v2
//! fields only when it wants something v1 cannot express, so the default wire
//! is byte-identical to v1; a v2 helper answers `protocol_version: 2` only to
//! a v2 request; a v1 helper ignores the extra request keys and answers v1,
//! which reads as "mean pooling, no rows". Plan package 1D implements the
//! helper behaviour; 1E sends v2 requests for event clips.

use std::collections::BTreeMap;

use minimappr_core::detector_families::{ClassifierClipKind, ClassifierScorePooling, DetectorFamily};
use serde::{Deserialize, Serialize};

pub const CLASSIFIER_HELPER_PROTOCOL_VERSION_V1: u32 = 1;
pub const CLASSIFIER_HELPER_PROTOCOL_VERSION_V2: u32 = 2;

/// The v2 fields of a request, flattened into it; absent = a v1 request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassifierHelperRequestOptions {
    pub protocol_version: u32,
    pub score_pooling: ClassifierScorePooling,
    pub include_segment_rows: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_kind: Option<ClassifierClipKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detector_family: Option<DetectorFamily>,
    /// Packet-derived time of the clip's first sample, ns since the epoch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_start_ns: Option<i64>,
}

impl ClassifierHelperRequestOptions {
    /// `None` when every option is v1's implicit behaviour (mean pooling, no
    /// rows, no clip metadata), so the request stays a v1 request. Called by
    /// plan 1E's event clips (`ComputePayload::classifier_render_clip`).
    // Live once `actors/dsp_compute.rs` stamps the clip (plan 1E integrator request).
    #[allow(dead_code)]
    pub fn when_needed(
        score_pooling: ClassifierScorePooling,
        include_segment_rows: bool,
        clip_kind: Option<ClassifierClipKind>,
        detector_family: Option<DetectorFamily>,
        clip_start_ns: Option<i64>,
    ) -> Option<Self> {
        let v1_equivalent = score_pooling == ClassifierScorePooling::Mean
            && !include_segment_rows
            && clip_kind.is_none()
            && detector_family.is_none()
            && clip_start_ns.is_none();
        (!v1_equivalent).then_some(Self {
            protocol_version: CLASSIFIER_HELPER_PROTOCOL_VERSION_V2,
            score_pooling,
            include_segment_rows,
            clip_kind,
            detector_family,
            clip_start_ns,
        })
    }
}

/// One classifier segment's scores, timed from the clip's first sample.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassifierSegmentRow {
    pub start_seconds: f64,
    pub end_seconds: f64,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub confidence: Option<f32>,
    #[serde(default)]
    pub scores: BTreeMap<String, f32>,
}

/// The v2 fields of a response, read alongside the v1 fields.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct ClassifierHelperResponseV2Fields {
    #[serde(default)]
    pub protocol_version: Option<u32>,
    #[serde(default)]
    pub score_pooling_applied: Option<ClassifierScorePooling>,
    #[serde(default)]
    pub segment_rows: Option<Vec<ClassifierSegmentRow>>,
}

/// What the helper actually did, after negotiation.
#[derive(Clone, Debug, PartialEq)]
pub struct NegotiatedClassifierHelperOutput {
    pub protocol_version: u32,
    pub score_pooling_applied: ClassifierScorePooling,
    pub segment_rows: Vec<ClassifierSegmentRow>,
}

impl Default for NegotiatedClassifierHelperOutput {
    /// A v1 answer: mean pooling over the clip, no rows.
    fn default() -> Self {
        Self {
            protocol_version: CLASSIFIER_HELPER_PROTOCOL_VERSION_V1,
            score_pooling_applied: ClassifierScorePooling::Mean,
            segment_rows: Vec::new(),
        }
    }
}

/// Reads a response's v2 fields against the version the request asked for.
/// A v2 field without `protocol_version: 2` (or a version the request did not
/// offer) is a contract violation, never silently dropped.
pub fn negotiate_classifier_helper_response(
    requested_protocol_version: u32,
    fields: ClassifierHelperResponseV2Fields,
) -> Result<NegotiatedClassifierHelperOutput, String> {
    match fields.protocol_version {
        None | Some(CLASSIFIER_HELPER_PROTOCOL_VERSION_V1) => {
            if fields.score_pooling_applied.is_some() || fields.segment_rows.is_some() {
                return Err("classifier helper sent v2 fields in a v1 response".to_string());
            }
            Ok(NegotiatedClassifierHelperOutput::default())
        }
        Some(version)
            if version == CLASSIFIER_HELPER_PROTOCOL_VERSION_V2
                && requested_protocol_version >= CLASSIFIER_HELPER_PROTOCOL_VERSION_V2 =>
        {
            let score_pooling_applied = fields.score_pooling_applied.ok_or_else(|| {
                "classifier helper v2 response omitted score_pooling_applied".to_string()
            })?;
            let segment_rows = fields.segment_rows.unwrap_or_default();
            for (index, row) in segment_rows.iter().enumerate() {
                let times_valid = row.start_seconds.is_finite()
                    && row.end_seconds.is_finite()
                    && 0.0 <= row.start_seconds
                    && row.start_seconds <= row.end_seconds;
                if !times_valid {
                    return Err(format!(
                        "classifier helper segment_rows[{index}] has invalid times"
                    ));
                }
            }
            Ok(NegotiatedClassifierHelperOutput {
                protocol_version: version,
                score_pooling_applied,
                segment_rows,
            })
        }
        Some(version) => Err(format!(
            "classifier helper answered protocol_version {version} to a v{requested_protocol_version} request"
        )),
    }
}

#[cfg(test)]
#[path = "classifier_helper_protocol_tests.rs"]
mod classifier_helper_protocol_tests;
