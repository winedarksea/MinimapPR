"""Classifier helper protocol v1/v2 wire shape, Python side.

Mirrors ``minimappr-ingest-sidecar/src/classifier_helper_protocol.rs``; both
read ``tests/fixtures/classifier_helper_protocol_cases.json``.

v1 request ``{request_id, pcm16le_b64 | pcm16le_path, sample_rate_hz}``; v1
response ``{request_id, label, label_confidence, scores, features}`` or
``{request_id, error}``. v2 adds optional request fields (``protocol_version``,
``score_pooling``, ``include_segment_rows``, ``clip_kind``,
``detector_family``, ``clip_start_ns``) and optional response fields
(``protocol_version``, ``score_pooling_applied``, ``segment_rows``).
Negotiation is per request: v2 keys count only with ``protocol_version >= 2``;
the helper answers with the v2 fields only to such a request, at
``min(requested, CLASSIFIER_HELPER_SUPPORTED_PROTOCOL_VERSION)``, so a v1
sidecar sees exactly the v1 response. The helper
(``sidecar_classifier_helper.classify_helper_request``) runs a v2 request
under its pooling scope (``classifiers/score_pooling.py``) and returns the
composite's merged, time-ordered member rows; ``score_pooling_applied`` is the
winning member's pooling (``mean`` when it could not pool).

Orthogonal to the version: ``sample_encoding`` + ``samples_b64`` carry
non-pcm16le audio (plan 4E, ``sidecar_classifier_helper_sample_encoding.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from minimappr.api.classifier_render_clip_contract import ClassifierClipKind
from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.core.detector_family_config import DetectorFamily
from minimappr.sidecar_classifier_helper_sample_encoding import HELPER_SUPPORTED_SAMPLE_ENCODINGS
from minimappr.utils.pcm_sample_codec import PcmSampleEncoding

CLASSIFIER_HELPER_PROTOCOL_VERSION_V1 = 1
CLASSIFIER_HELPER_PROTOCOL_VERSION_V2 = 2
CLASSIFIER_HELPER_SUPPORTED_PROTOCOL_VERSION = CLASSIFIER_HELPER_PROTOCOL_VERSION_V2


class ClassifierHelperProtocolError(ValueError):
    """A helper request or response breaks the wire contract."""


@dataclass(frozen=True, slots=True)
class ClassifierSegmentRow:
    """One classifier segment's scores, timed from the clip's first sample."""

    start_seconds: float
    end_seconds: float
    label: str | None
    confidence: float | None
    scores: dict[str, float]

    def to_wire(self) -> dict[str, Any]:
        return {
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "label": self.label,
            "confidence": self.confidence,
            "scores": dict(self.scores),
        }


@dataclass(frozen=True, slots=True)
class ClassifierHelperRequest:
    request_id: int
    sample_rate_hz: int
    pcm16le_b64: str | None
    pcm16le_path: str | None
    protocol_version: int = CLASSIFIER_HELPER_PROTOCOL_VERSION_V1
    score_pooling: ClassifierScorePooling = ClassifierScorePooling.MEAN
    include_segment_rows: bool = False
    clip_kind: ClassifierClipKind | None = None
    detector_family: DetectorFamily | None = None
    clip_start_ns: int | None = None
    sample_encoding: PcmSampleEncoding = PcmSampleEncoding.PCM16LE
    samples_b64: str | None = None

    @property
    def response_protocol_version(self) -> int:
        return min(self.protocol_version, CLASSIFIER_HELPER_SUPPORTED_PROTOCOL_VERSION)


def _enum_or_error(enum_type, payload: dict[str, Any], key: str, default):
    value = payload.get(key)
    if value is None:
        return default
    try:
        return enum_type(value)
    except ValueError as exc:
        raise ClassifierHelperProtocolError(f"request {key} {value!r} is not one of {[m.value for m in enum_type]}") from exc


def _sample_encoding_or_error(payload: dict[str, Any]) -> PcmSampleEncoding:
    value = payload.get("sample_encoding")
    if value is None:
        return PcmSampleEncoding.PCM16LE
    supported = [encoding.value for encoding in HELPER_SUPPORTED_SAMPLE_ENCODINGS]
    if value not in supported:
        raise ClassifierHelperProtocolError(f"request sample_encoding {value!r} is not one of {supported}")
    return PcmSampleEncoding(value)


def parse_classifier_helper_request(payload: dict[str, Any]) -> ClassifierHelperRequest:
    request_id = int(payload["request_id"])
    sample_rate_hz = int(payload["sample_rate_hz"])
    pcm16le_b64 = payload.get("pcm16le_b64")
    pcm16le_path = payload.get("pcm16le_path")
    sample_encoding = _sample_encoding_or_error(payload)
    samples_b64 = payload.get("samples_b64")
    samples_b64 = None if samples_b64 is None else str(samples_b64)
    protocol_version = payload.get("protocol_version")
    if protocol_version is None or int(protocol_version) < CLASSIFIER_HELPER_PROTOCOL_VERSION_V2:
        # A v1 request: any v2-looking keys are not part of its contract.
        return ClassifierHelperRequest(
            request_id=request_id,
            sample_rate_hz=sample_rate_hz,
            pcm16le_b64=None if pcm16le_b64 is None else str(pcm16le_b64),
            pcm16le_path=None if pcm16le_path is None else str(pcm16le_path),
            sample_encoding=sample_encoding,
            samples_b64=samples_b64,
        )
    clip_start_ns = payload.get("clip_start_ns")
    if clip_start_ns is not None and (isinstance(clip_start_ns, bool) or not isinstance(clip_start_ns, int)):
        raise ClassifierHelperProtocolError(f"request clip_start_ns must be an integer, got {clip_start_ns!r}")
    return ClassifierHelperRequest(
        request_id=request_id,
        sample_rate_hz=sample_rate_hz,
        pcm16le_b64=None if pcm16le_b64 is None else str(pcm16le_b64),
        pcm16le_path=None if pcm16le_path is None else str(pcm16le_path),
        protocol_version=int(protocol_version),
        score_pooling=_enum_or_error(ClassifierScorePooling, payload, "score_pooling", ClassifierScorePooling.MEAN),
        include_segment_rows=bool(payload.get("include_segment_rows", False)),
        clip_kind=_enum_or_error(ClassifierClipKind, payload, "clip_kind", None),
        detector_family=_enum_or_error(DetectorFamily, payload, "detector_family", None),
        clip_start_ns=clip_start_ns,
        sample_encoding=sample_encoding,
        samples_b64=samples_b64,
    )


def classifier_helper_response(
    request: ClassifierHelperRequest,
    *,
    label: str | None,
    confidence: float,
    scores: dict[str, float],
    features: dict[str, Any],
    score_pooling_applied: ClassifierScorePooling = ClassifierScorePooling.MEAN,
    segment_rows: tuple[ClassifierSegmentRow, ...] = (),
) -> dict[str, Any]:
    """The v1 response, plus the v2 fields only for a v2 request."""
    response: dict[str, Any] = {
        "request_id": request.request_id,
        "label": label,
        "label_confidence": confidence,
        "scores": scores,
        "features": features,
    }
    if request.protocol_version >= CLASSIFIER_HELPER_PROTOCOL_VERSION_V2:
        response["protocol_version"] = request.response_protocol_version
        response["score_pooling_applied"] = ClassifierScorePooling(score_pooling_applied).value
        response["segment_rows"] = [row.to_wire() for row in segment_rows]
    return response


@dataclass(frozen=True, slots=True)
class NegotiatedClassifierHelperOutput:
    protocol_version: int = CLASSIFIER_HELPER_PROTOCOL_VERSION_V1
    score_pooling_applied: ClassifierScorePooling = ClassifierScorePooling.MEAN
    segment_rows: tuple[ClassifierSegmentRow, ...] = ()


def _parse_segment_row(row: Any, index: int) -> ClassifierSegmentRow:
    if not isinstance(row, dict):
        raise ClassifierHelperProtocolError(f"classifier helper segment_rows[{index}] must be an object")
    start_seconds = row.get("start_seconds")
    end_seconds = row.get("end_seconds")
    times_valid = (
        all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in (start_seconds, end_seconds))
        and math.isfinite(start_seconds)
        and math.isfinite(end_seconds)
        and 0.0 <= start_seconds <= end_seconds
    )
    if not times_valid:
        raise ClassifierHelperProtocolError(f"classifier helper segment_rows[{index}] has invalid times")
    confidence = row.get("confidence")
    return ClassifierSegmentRow(
        start_seconds=float(start_seconds),
        end_seconds=float(end_seconds),
        label=row.get("label"),
        confidence=None if confidence is None else float(confidence),
        scores={str(key): float(value) for key, value in (row.get("scores") or {}).items()},
    )


def negotiate_classifier_helper_response(
    requested_protocol_version: int, response: dict[str, Any]
) -> NegotiatedClassifierHelperOutput:
    """The sidecar's reading of a response (same rules and messages as Rust)."""
    protocol_version = response.get("protocol_version")
    has_v2_fields = response.get("score_pooling_applied") is not None or response.get("segment_rows") is not None
    if protocol_version in (None, CLASSIFIER_HELPER_PROTOCOL_VERSION_V1):
        if has_v2_fields:
            raise ClassifierHelperProtocolError("classifier helper sent v2 fields in a v1 response")
        return NegotiatedClassifierHelperOutput()
    if protocol_version == CLASSIFIER_HELPER_PROTOCOL_VERSION_V2 and (
        requested_protocol_version >= CLASSIFIER_HELPER_PROTOCOL_VERSION_V2
    ):
        pooling = response.get("score_pooling_applied")
        if pooling is None:
            raise ClassifierHelperProtocolError("classifier helper v2 response omitted score_pooling_applied")
        rows = tuple(_parse_segment_row(row, index) for index, row in enumerate(response.get("segment_rows") or []))
        return NegotiatedClassifierHelperOutput(
            protocol_version=protocol_version,
            score_pooling_applied=ClassifierScorePooling(pooling),
            segment_rows=rows,
        )
    raise ClassifierHelperProtocolError(
        f"classifier helper answered protocol_version {protocol_version} "
        f"to a v{requested_protocol_version} request"
    )
