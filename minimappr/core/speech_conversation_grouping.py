"""Conversation grouping for transcript rows (S5): assigns ``conversation_id``.

A row joins an open conversation when it is *near* it and the silence between
them is at most ``speech_conversation_gap_seconds`` (C3, PATCH-able):

* near = shares a zone id with the conversation, or the same track id; rows
  with neither zone nor track are near only to conversations on the same node
  that are also zoneless and trackless (the node is all we know of them).
* gap = this row's voiced start minus the conversation's latest voiced end
  (negative when they overlap, which always qualifies).

When several conversations qualify the one heard most recently wins (ids are
written to rows immediately, so conversations are never merged afterwards).
Each match widens the conversation's zone and track sets.

Ids are deterministic: ``conv-`` + SHA-1 of the founding row's node, voiced
start and sorted zones/track, so replaying the same utterances yields the same
ids. State is in memory: a restart starts new conversations.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable

from minimappr.core.speech_config import SpeechConfig

NANOSECONDS_PER_SECOND = 1_000_000_000
CONVERSATION_ID_PREFIX = "conv-"
CONVERSATION_ID_HASH_HEX_CHARS = 16


@dataclass(frozen=True, slots=True)
class SpeechConversationGroupingConfig:
    """``out_of_order_tolerance_seconds``: rows can arrive out of audio-time order
    (several nodes, one utterance queue, utterances up to 20 s long), so a
    conversation is kept this long past the point it could still be joined
    before it is forgotten."""

    out_of_order_tolerance_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.out_of_order_tolerance_seconds < 0.0:
            raise ValueError("out_of_order_tolerance_seconds must be >= 0")


@dataclass(frozen=True, slots=True)
class ConversationRowKey:
    """What grouping needs from one transcript row."""

    node_id: str
    track_id: str | None
    zone_ids: tuple[str, ...]
    utterance_start_ns: int
    utterance_end_ns: int


@dataclass(slots=True)
class _OpenConversation:
    conversation_id: str
    node_id: str
    zone_ids: set[str] = field(default_factory=set)
    track_ids: set[str] = field(default_factory=set)
    first_start_ns: int = 0
    last_end_ns: int = 0

    @property
    def unlocated(self) -> bool:
        return not self.zone_ids and not self.track_ids


def deterministic_conversation_id(row: ConversationRowKey) -> str:
    material = "|".join(
        (row.node_id, str(row.utterance_start_ns), ",".join(sorted(row.zone_ids)), row.track_id or "")
    )
    digest = hashlib.sha1(material.encode("utf-8")).hexdigest()[:CONVERSATION_ID_HASH_HEX_CHARS]
    return f"{CONVERSATION_ID_PREFIX}{digest}"


class SpeechConversationGrouper:
    def __init__(
        self,
        *,
        speech_config_provider: Callable[[], SpeechConfig],
        config: SpeechConversationGroupingConfig = SpeechConversationGroupingConfig(),
    ) -> None:
        self._speech_config_provider = speech_config_provider
        self._config = config
        self._open: list[_OpenConversation] = []
        self._latest_start_ns: int | None = None

    def assign(self, row: ConversationRowKey) -> str:
        gap_ns = int(self._speech_config_provider().conversation_gap_seconds * NANOSECONDS_PER_SECOND)
        self._latest_start_ns = max(row.utterance_start_ns, self._latest_start_ns or row.utterance_start_ns)
        self._forget_expired(gap_ns)
        matches = [
            conversation
            for conversation in self._open
            if self._is_near(conversation, row) and self._within_gap(conversation, row, gap_ns)
        ]
        if matches:
            chosen = max(matches, key=lambda conversation: (conversation.last_end_ns, conversation.conversation_id))
            chosen.zone_ids.update(row.zone_ids)
            if row.track_id is not None:
                chosen.track_ids.add(row.track_id)
            chosen.first_start_ns = min(chosen.first_start_ns, row.utterance_start_ns)
            chosen.last_end_ns = max(chosen.last_end_ns, row.utterance_end_ns)
            return chosen.conversation_id
        conversation = _OpenConversation(
            conversation_id=deterministic_conversation_id(row),
            node_id=row.node_id,
            zone_ids=set(row.zone_ids),
            track_ids={row.track_id} if row.track_id is not None else set(),
            first_start_ns=row.utterance_start_ns,
            last_end_ns=row.utterance_end_ns,
        )
        self._open.append(conversation)
        return conversation.conversation_id

    @staticmethod
    def _is_near(conversation: _OpenConversation, row: ConversationRowKey) -> bool:
        if conversation.zone_ids.intersection(row.zone_ids):
            return True
        if row.track_id is not None and row.track_id in conversation.track_ids:
            return True
        row_unlocated = not row.zone_ids and row.track_id is None
        return row_unlocated and conversation.unlocated and conversation.node_id == row.node_id

    @staticmethod
    def _within_gap(conversation: _OpenConversation, row: ConversationRowKey, gap_ns: int) -> bool:
        # Symmetric so an out-of-order row just before the conversation also joins.
        return row.utterance_start_ns - conversation.last_end_ns <= gap_ns and conversation.first_start_ns - row.utterance_end_ns <= gap_ns

    def _forget_expired(self, gap_ns: int) -> None:
        tolerance_ns = int(self._config.out_of_order_tolerance_seconds * NANOSECONDS_PER_SECOND)
        horizon_ns = (self._latest_start_ns or 0) - gap_ns - tolerance_ns
        self._open = [conversation for conversation in self._open if conversation.last_end_ns >= horizon_ns]

    def open_conversation_count(self) -> int:
        return len(self._open)
