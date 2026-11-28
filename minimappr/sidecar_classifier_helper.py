"""Persistent stdin/stdout helper classifying sidecar render audio.

Runs the ``localized_render`` routing composite (YAMNet + BirdNET, plus any
chains such as the drone head) on renders handed over by the Rust sidecar.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from minimappr.classifiers.factory import create_context_classifier
from minimappr.classifiers.routing import CONTEXT_LOCALIZED_RENDER
from minimappr.config import Settings
from minimappr.sidecar_classifier_helper_protocol import (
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


def _emit_response(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main() -> None:
    settings = Settings.from_env()
    classifier = create_context_classifier(settings, CONTEXT_LOCALIZED_RENDER)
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
                classification = classifier.classify(
                    audio,
                    request.sample_rate_hz,
                )
                # Protocol v2 pooling / segment rows land with plan 1D; until
                # then a v2 request is answered truthfully as mean, no rows.
                _emit_response(
                    classifier_helper_response(
                        request,
                        label=classification.label,
                        confidence=classification.confidence,
                        scores=classification.scores,
                        features=_json_safe_features(classification.features),
                    )
                )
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