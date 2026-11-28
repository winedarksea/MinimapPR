"""Persistent stdin/stdout helper classifying sidecar render audio.

Runs the ``localized_render`` routing composite (YAMNet + BirdNET, plus any
chains such as the drone head) on renders handed over by the Rust sidecar; a
v2 request whose ``clip_kind`` has its own routing context (a continuous-source
clip: ``continuous_clip``, plan 3E) runs that context instead
(``classifiers/clip_kind_routing.py``).
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from minimappr.classifiers.base import AudioClassifier
from minimappr.classifiers.clip_kind_routing import (
    classifier_clip_kind_scope,
    create_clip_kind_routed_classifier,
)
from minimappr.classifiers.score_pooling import (
    DEFAULT_CLASSIFIER_SCORE_POOLING_REQUEST,
    SCORE_POOLING_APPLIED_FEATURE_KEY,
    SEGMENT_ROWS_FEATURE_KEY,
    ClassifierScorePoolingRequest,
    classifier_score_pooling_scope,
    segment_rows_from_wire,
)
from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.config import Settings
from minimappr.sidecar_classifier_helper_protocol import (
    CLASSIFIER_HELPER_PROTOCOL_VERSION_V2,
    ClassifierHelperRequest,
    classifier_helper_response,
    parse_classifier_helper_request,
)


def _decode_pcm16le_mono(path: Path) -> np.ndarray:
    raw_bytes = path.read_bytes()
    return _decode_pcm16le_mono_bytes(raw_bytes)


def _decode_pcm16le_mono_bytes(raw_bytes: bytes) -> np.ndarray:
    if len(raw_bytes) % 2 != 0:
        raise ValueError("PCM16LE render has an odd byte length")
    return np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0


def _json_safe_features(features: dict[str, Any]) -> dict[str, Any]:
    """Drop anything json.dumps can't serialize (defensive: composite/chained
    classifiers already strip embedding ndarrays)."""
    safe: dict[str, Any] = {}
    for key, value in features.items():
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        safe[key] = value
    return safe


def classify_helper_request(
    classifier: AudioClassifier,
    request: ClassifierHelperRequest,
    audio: np.ndarray,
) -> dict[str, Any]:
    """Classify one render under the request's pooling and build the response.

    A v1 request runs in the default scope (mean, no rows) so its response is
    byte-identical to before v2 existed. ``score_pooling_applied`` is what the
    winning member reported (absent = mean): a classifier that cannot pool is
    never claimed to have done so.
    """
    pooling_request = (
        ClassifierScorePoolingRequest(
            pooling=request.score_pooling,
            include_segment_rows=request.include_segment_rows,
        )
        if request.protocol_version >= CLASSIFIER_HELPER_PROTOCOL_VERSION_V2
        else DEFAULT_CLASSIFIER_SCORE_POOLING_REQUEST
    )
    # A v1 request carries no clip_kind (None): a survey render, as before.
    with classifier_score_pooling_scope(pooling_request), classifier_clip_kind_scope(request.clip_kind):
        classification = classifier.classify(audio, request.sample_rate_hz)
    features = _json_safe_features(classification.features)
    # Rows travel in the protocol field; keeping them in features too would
    # send them twice. timed_labels stay in features for the detection record.
    segment_rows = segment_rows_from_wire(features.pop(SEGMENT_ROWS_FEATURE_KEY, None) or ())
    score_pooling_applied = ClassifierScorePooling(
        features.get(SCORE_POOLING_APPLIED_FEATURE_KEY, ClassifierScorePooling.MEAN.value)
    )
    return classifier_helper_response(
        request,
        label=classification.label,
        confidence=classification.confidence,
        scores=classification.scores,
        features=features,
        score_pooling_applied=score_pooling_applied,
        segment_rows=segment_rows,
    )


def _emit_response(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main() -> None:
    settings = Settings.from_env()
    classifier = create_clip_kind_routed_classifier(settings)
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue

            request_id = -1
            try:
                payload = json.loads(line)
                request_id = int(payload["request_id"])
                request = parse_classifier_helper_request(payload)
                if request.pcm16le_b64 is not None:
                    audio = _decode_pcm16le_mono_bytes(base64.b64decode(request.pcm16le_b64))
                else:
                    audio = _decode_pcm16le_mono(Path(str(request.pcm16le_path)))
                _emit_response(classify_helper_request(classifier, request, audio))
            except Exception as exc:  # noqa: BLE001
                _emit_response(
                    {
                        "request_id": request_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    finally:
        classifier.close()


if __name__ == "__main__":
    main()