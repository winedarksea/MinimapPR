"""Convert raw ``transcripts`` rows into the live-event record and the hand-off API shape.

Storage rows carry JSON columns (``zone_ids_json``, ``word_timings_json``) and
a server filesystem ``audio_path``. Two consumers need them decoded:

- the split-process live relay, which must emit exactly the payload
  ``FusionNode._on_transcript`` emits in the combined role
  (:func:`transcript_record_from_row` -> ``TranscriptRecord``);
- the transcript query API for the LLM hand-off (:func:`transcript_api_view`),
  whose shape is a stable contract (documented in ``api/speech_routes.py``).
"""

from __future__ import annotations

import json
from typing import Any

from minimappr.models import TranscriptRecord

TRANSCRIPT_AUDIO_URL_TEMPLATE = "/api/v1/transcripts/{transcript_id}/audio"


def _decoded_zone_ids(row: dict) -> list[str]:
    raw_zone_ids = row.get("zone_ids_json")
    if raw_zone_ids is None:
        return []
    return [str(zone_id) for zone_id in json.loads(raw_zone_ids)]


def _decoded_word_timings(row: dict) -> list[dict] | None:
    raw_word_timings = row.get("word_timings_json")
    if raw_word_timings is None:
        return None
    return list(json.loads(raw_word_timings))


def transcript_record_from_row(row: dict) -> TranscriptRecord:
    """Rebuild the ``TranscriptRecord`` the ingest process persisted."""
    record_fields = {name: row[name] for name in TranscriptRecord.model_fields if name in row}
    record_fields["zone_ids"] = _decoded_zone_ids(row)
    record_fields["word_timings"] = _decoded_word_timings(row)
    return TranscriptRecord(**record_fields)


def transcript_api_view(row: dict) -> dict[str, Any]:
    """Stable hand-off shape for one utterance (see ``speech_routes`` module docstring)."""
    has_audio = bool(row.get("audio_path"))
    return {
        "id": row["id"],
        "text": row["text"],
        "language": row.get("language"),
        "confidence": row.get("confidence"),
        "stt_engine": row.get("stt_engine"),
        "stt_model": row.get("model"),
        "node_id": row.get("node_id"),
        "sensor_id": row.get("sensor_id"),
        "attribution_tier": row.get("attribution_tier"),
        "track_id": row.get("track_id"),
        "zone_ids": _decoded_zone_ids(row),
        "conversation_id": row.get("conversation_id"),
        "utterance_start_ns": row.get("utterance_start_ns"),
        "utterance_end_ns": row.get("utterance_end_ns"),
        "clip_start_ns": row["start_ns"],
        "clip_end_ns": row["end_ns"],
        "extraction_method": row.get("extraction_method"),
        "word_timings": _decoded_word_timings(row),
        "speech_probability": row.get("trigger_confidence"),
        "detection_id": row.get("detection_id"),
        "created_ns": row["created_ns"],
        "has_audio": has_audio,
        "audio_url": TRANSCRIPT_AUDIO_URL_TEMPLATE.format(transcript_id=row["id"]) if has_audio else None,
    }
