"""How a calibration manifest states audio a node lost, and nodes that have none."""

from __future__ import annotations

from dataclasses import asdict
from enum import StrEnum
from typing import Any

from minimappr.core.capture_completeness import CaptureAudioLosses


class NodeWithoutAudioReason(StrEnum):
    NO_PACKETS_RECEIVED = "no_packets_received"
    # Packets came, but no clock among them could be right.
    NO_POSSIBLE_PACKET_TIME = "no_possible_packet_time"
    NO_AUDIO_IN_TIME_WINDOW = "no_audio_in_time_window"
    # The server log has the exception.
    EXTRACTION_FAILED = "extraction_failed"


def audio_losses_manifest_fields(losses: CaptureAudioLosses) -> dict[str, int]:
    return asdict(losses)


def node_without_audio_reason(losses: CaptureAudioLosses, *, holds_samples: bool) -> NodeWithoutAudioReason:
    if holds_samples:
        return NodeWithoutAudioReason.NO_AUDIO_IN_TIME_WINDOW
    if losses.samples_not_placed > 0:
        return NodeWithoutAudioReason.NO_POSSIBLE_PACKET_TIME
    return NodeWithoutAudioReason.NO_PACKETS_RECEIVED


def node_without_audio_manifest_entry(
    node_id: str, reason: NodeWithoutAudioReason, losses: CaptureAudioLosses
) -> dict[str, Any]:
    return {"node_id": node_id, "reason": reason, "audio_losses": audio_losses_manifest_fields(losses)}
