"""Compact, JSON-safe transport for clip embeddings.

Raw 1024-d float32 embeddings are ndarrays and get stripped before
``feature_summary_json`` and the sidecar bridge. The compact form (uint8 +
one per-vector scale, base64) survives those strip points and every JSON hop,
so similarity retrieval can persist it without a second classifier pass.

Contract: vectors are L2-normalised before quantisation, so a decoded vector
is a unit vector and cosine similarity is a plain dot product. Only
non-negative embeddings are supported (YAMNet's are post-ReLU); a signed
embedding would need a zero offset this format does not carry.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

import numpy as np

COMPACT_EMBEDDING_FEATURE_KEY = "embedding_compact"
_QUANTIZATION_LEVELS = 255
# Float noise below this is treated as zero; anything more negative means the
# embedding is signed and cannot be represented.
_NEGATIVE_TOLERANCE = 1e-6
_EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class QuantizedEmbedding:
    """Storage form: raw uint8 codes plus the scale that maps them back."""

    model: str
    prep_version: str
    dim: int
    scale: float
    codes: bytes


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= _EPSILON:
        return np.zeros_like(vector)
    return vector / norm


def quantize_embedding(vector: np.ndarray, model: str, prep_version: str) -> QuantizedEmbedding:
    values = np.asarray(vector, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("cannot quantize an empty embedding")
    if float(values.min()) < -_NEGATIVE_TOLERANCE:
        raise ValueError("compact embedding codec only supports non-negative embeddings")
    normalized = _l2_normalize(np.clip(values, 0.0, None))
    peak = float(normalized.max())
    scale = peak / _QUANTIZATION_LEVELS if peak > 0.0 else 0.0
    if scale > 0.0:
        codes = np.clip(np.rint(normalized / scale), 0, _QUANTIZATION_LEVELS).astype(np.uint8)
    else:
        codes = np.zeros(values.size, dtype=np.uint8)
    return QuantizedEmbedding(
        model=str(model),
        prep_version=str(prep_version),
        dim=int(values.size),
        scale=float(scale),
        codes=codes.tobytes(),
    )


def dequantize_codes(codes: bytes, scale: float) -> np.ndarray:
    """Unit float32 vector from stored codes (zero vector stays zero)."""
    values = np.frombuffer(codes, dtype=np.uint8).astype(np.float32) * np.float32(scale)
    return _l2_normalize(values).astype(np.float32)


def encode_compact_embedding(vector: np.ndarray, model: str, prep_version: str) -> dict[str, Any]:
    quantized = quantize_embedding(vector, model, prep_version)
    return compact_embedding_to_wire(quantized)


def compact_embedding_to_wire(quantized: QuantizedEmbedding) -> dict[str, Any]:
    return {
        "model": quantized.model,
        "prep": quantized.prep_version,
        "dim": quantized.dim,
        "scale": quantized.scale,
        "b64": base64.b64encode(quantized.codes).decode("ascii"),
    }


def compact_embedding_from_wire(payload: Any) -> QuantizedEmbedding:
    """Validate a wire dict; raises ValueError on any malformed field."""
    if not isinstance(payload, dict):
        raise ValueError("compact embedding must be an object")
    try:
        model = str(payload["model"])
        prep_version = str(payload["prep"])
        dim = int(payload["dim"])
        scale = float(payload["scale"])
        codes = base64.b64decode(str(payload["b64"]), validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed compact embedding: {exc}") from exc
    if dim <= 0 or len(codes) != dim:
        raise ValueError(f"compact embedding dim {dim} does not match {len(codes)} codes")
    if not np.isfinite(scale) or scale < 0.0:
        raise ValueError(f"compact embedding scale {scale} is invalid")
    return QuantizedEmbedding(model=model, prep_version=prep_version, dim=dim, scale=scale, codes=codes)


def decode_compact_embedding(payload: dict[str, Any]) -> np.ndarray:
    quantized = compact_embedding_from_wire(payload)
    return dequantize_codes(quantized.codes, quantized.scale)


def _is_compact_embedding_key(key: str) -> bool:
    # Composite members are namespaced "member:key"; the primary member is not.
    return key == COMPACT_EMBEDDING_FEATURE_KEY or key.endswith(f":{COMPACT_EMBEDDING_FEATURE_KEY}")


def strip_compact_embeddings(features: dict[str, Any]) -> None:
    """Drop every compact-embedding key in place, without decoding."""
    for key in [key for key in features if _is_compact_embedding_key(key)]:
        del features[key]


def pop_compact_embedding(features: dict[str, Any]) -> QuantizedEmbedding | None:
    """Remove every compact-embedding key from ``features`` and return one.

    The unprefixed (primary member) key wins. Removal is unconditional so the
    ~1.4 KB payload never reaches ``feature_summary_json`` or live broadcasts;
    a malformed payload raises rather than silently storing nothing.
    """
    keys = sorted(
        (key for key in features if _is_compact_embedding_key(key)),
        key=lambda key: key != COMPACT_EMBEDDING_FEATURE_KEY,
    )
    payloads = [features.pop(key) for key in keys]
    if not payloads:
        return None
    return compact_embedding_from_wire(payloads[0])
