"""Shared builders for the S4 transcript API / relay / orphan-sweep tests."""

from __future__ import annotations

from minimappr.models import TranscriptRecord

UTTERANCE_DURATION_NS = 1_000_000_000
CLIP_ROLL_NS = 300_000_000


def make_transcript_record(
    transcript_id: str,
    *,
    utterance_start_ns: int,
    node_id: str = "node-a",
    track_id: str | None = None,
    zone_ids: tuple[str, ...] = (),
    conversation_id: str | None = None,
    attribution_tier: str = "node_only",
    audio_path: str | None = None,
    created_ns: int | None = None,
    word_timings: list[dict] | None = None,
) -> TranscriptRecord:
    return TranscriptRecord(
        id=transcript_id,
        node_id=node_id,
        sensor_id=f"{node_id}:ch0",
        start_ns=utterance_start_ns - CLIP_ROLL_NS,
        end_ns=utterance_start_ns + UTTERANCE_DURATION_NS + CLIP_ROLL_NS,
        text=f"utterance {transcript_id}",
        model="moonshine-tiny",
        trigger_confidence=0.9,
        audio_path=audio_path,
        detection_id=None,
        created_ns=created_ns if created_ns is not None else utterance_start_ns,
        track_id=track_id,
        attribution_tier=attribution_tier,
        zone_ids=list(zone_ids),
        conversation_id=conversation_id,
        utterance_start_ns=utterance_start_ns,
        utterance_end_ns=utterance_start_ns + UTTERANCE_DURATION_NS,
        extraction_method="clearest_channel",
        stt_engine="moonshine",
        language="en",
        confidence=0.8,
        word_timings=word_timings,
    )
