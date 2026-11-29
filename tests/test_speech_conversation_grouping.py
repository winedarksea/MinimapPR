"""S5 conversation grouping: a 3-utterance exchange shares an id, the gap splits it,
ids are deterministic, proximity is zone / track / (unlocated) node."""

from __future__ import annotations

from minimappr.config import Settings
from minimappr.core.speech_conversation_grouping import (
    ConversationRowKey,
    SpeechConversationGrouper,
    SpeechConversationGroupingConfig,
)

NS = 1_000_000_000


def _row(start_s, *, end_s=None, zones=("zone-till",), track=None, node="node-a"):
    end_s = start_s + 2.0 if end_s is None else end_s
    return ConversationRowKey(
        node_id=node, track_id=track, zone_ids=tuple(zones), utterance_start_ns=int(start_s * NS), utterance_end_ns=int(end_s * NS)
    )


def _grouper(gap_s: float = 10.0, **config):
    settings = Settings(speech_conversation_gap_seconds=gap_s)
    return SpeechConversationGrouper(speech_config_provider=settings.speech_config, config=SpeechConversationGroupingConfig(**config))


def _exchange_then_gap():
    # A asks (0-2 s), B answers (4-6 s, other track, same zone), A again (9-11 s);
    # 25 s of silence (> 10 s gap) -> the next utterance opens a new conversation.
    return [
        _row(0.0, track="trk-a"),
        _row(4.0, track="trk-b"),
        _row(9.0, track="trk-a"),
        _row(36.0, track="trk-a"),
    ]


def test_three_utterance_exchange_shares_an_id_and_the_gap_splits_it():
    grouper = _grouper()
    ids = [grouper.assign(row) for row in _exchange_then_gap()]
    assert ids[0] == ids[1] == ids[2]
    assert ids[3] != ids[0]
    assert all(conversation_id.startswith("conv-") for conversation_id in ids)


def test_ids_are_deterministic_across_replays():
    first = [_grouper().assign(row) for row in _exchange_then_gap()[:1]]
    replay_grouper, grouper = _grouper(), _grouper()
    assert [grouper.assign(row) for row in _exchange_then_gap()] == [replay_grouper.assign(row) for row in _exchange_then_gap()]
    assert first[0] == _grouper().assign(_exchange_then_gap()[0])


def test_different_zones_are_different_conversations():
    grouper = _grouper()
    till = grouper.assign(_row(0.0, zones=("zone-till",)))
    aisle = grouper.assign(_row(1.0, zones=("zone-aisle",)))
    assert till != aisle
    assert grouper.assign(_row(3.0, zones=("zone-aisle",))) == aisle


def test_same_track_moving_between_zones_stays_in_its_conversation():
    grouper = _grouper()
    first = grouper.assign(_row(0.0, zones=("zone-till",), track="trk-a"))
    assert grouper.assign(_row(5.0, zones=("zone-aisle",), track="trk-a")) == first
    # The conversation now covers the aisle too.
    assert grouper.assign(_row(9.0, zones=("zone-aisle",), track="trk-c")) == first


def test_unlocated_rows_group_by_node_only():
    grouper = _grouper()
    node_a = grouper.assign(_row(0.0, zones=(), node="node-a"))
    assert grouper.assign(_row(3.0, zones=(), node="node-a")) == node_a
    assert grouper.assign(_row(4.0, zones=(), node="node-b")) != node_a
    assert grouper.assign(_row(5.0, zones=("zone-till",), node="node-a")) != node_a


def test_out_of_order_row_joins_and_patched_gap_applies():
    grouper = _grouper()
    late_conversation = grouper.assign(_row(20.0))
    assert grouper.assign(_row(12.0, end_s=14.0)) == late_conversation  # arrives late, 6 s before
    tight = _grouper(gap_s=1.0)
    assert tight.assign(_row(0.0)) != tight.assign(_row(4.0))


def test_expired_conversations_are_forgotten():
    grouper = _grouper(out_of_order_tolerance_seconds=0.0)
    grouper.assign(_row(0.0))
    grouper.assign(_row(100.0, zones=("zone-aisle",)))
    assert grouper.open_conversation_count() == 1
