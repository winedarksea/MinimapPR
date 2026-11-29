"""Sample-encoding side of the classifier helper protocol (use-case plan 4E).

Twin of ``minimappr-ingest-sidecar/src/classifier_helper_sample_encoding.rs``;
both read ``tests/fixtures/classifier_helper_sample_encoding_cases.json``.

Before its first non-pcm16le render on a helper process the sidecar sends
``{request_id, capabilities_query: true}``; this helper answers with the
encodings it reads. A pre-4E helper answers that query with an error, which
the sidecar reads as "pcm16le only" and keeps sending the legacy pcm16le
render. A request carrying ``sample_encoding`` (not pcm16le) holds its audio in
``samples_b64``; otherwise the v1 ``pcm16le_b64`` / ``pcm16le_path`` keys apply.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np

from minimappr.utils.pcm_sample_codec import PcmSampleEncoding, decode_pcm_samples

CAPABILITIES_QUERY_KEY = "capabilities_query"
HELPER_SUPPORTED_SAMPLE_ENCODINGS = (PcmSampleEncoding.PCM16LE, PcmSampleEncoding.F32LE)


def is_capabilities_query(payload: dict[str, Any]) -> bool:
    return payload.get(CAPABILITIES_QUERY_KEY) is True


def capabilities_response(request_id: int) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "sample_encodings": [encoding.value for encoding in HELPER_SUPPORTED_SAMPLE_ENCODINGS],
    }


def decode_helper_request_audio(
    sample_encoding: PcmSampleEncoding,
    samples_b64: str | None,
    pcm16le_b64: str | None,
    pcm16le_path: str | None,
) -> np.ndarray:
    """Mono float32 audio of a parsed request (``ClassifierHelperRequest`` fields)."""
    if sample_encoding is not PcmSampleEncoding.PCM16LE:
        if samples_b64 is None:
            raise ValueError(f"{sample_encoding.value} request carries no samples_b64")
        return decode_pcm_samples(base64.b64decode(samples_b64), sample_encoding)
    if pcm16le_b64 is not None:
        raw = base64.b64decode(pcm16le_b64)
    elif pcm16le_path is not None:
        raw = Path(pcm16le_path).read_bytes()
    else:
        raise ValueError("pcm16le request carries neither pcm16le_b64 nor pcm16le_path")
    return decode_pcm_samples(raw, PcmSampleEncoding.PCM16LE)
