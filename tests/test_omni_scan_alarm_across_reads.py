"""T3/T4 alarms need 12-15 s, more than a shortened scan clip holds.

The real scanner, buffer, composite and alarm detector; only the bird model is
a stub, which records the clips it is given.
"""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.classifiers.composite import CompositeClassifier, CompositeMember
from minimappr.classifiers.temporal_alarm import T3_TEMPLATE, T4_TEMPLATE, TemporalAlarmClassifier
from minimappr.core.omni_scan_classifier_binding import OmniScanClassifier
from tests.test_omni_scan_new_audio import _buffer, _end_s, _scanner, _Stream
from tests.test_omni_scanner import _StubClassifier
from tests.test_temporal_alarm_classifier import SAMPLE_RATE_HZ, _pulse_train

ALARM_LABELS = {"alarm_t3", "alarm_t4"}


class _RecordingBirdModel(_StubClassifier):
    def __init__(self) -> None:
        super().__init__(label="unknown", confidence=0.0)
        self.clip_seconds: list[float] = []

    def classify(self, samples, sample_rate_hz):
        self.clip_seconds.append(samples.size / sample_rate_hz)
        return super().classify(samples, sample_rate_hz)


def _stream_with_alarms(*alarms) -> _Stream:
    """Quiet noise with ``(start_s, template, cycles)`` pulse trains in it."""
    stream = _Stream(_buffer(), rate_hz=SAMPLE_RATE_HZ, level=0.002)
    for start_s, template, cycles in alarms:
        train = _pulse_train(template, cycles, tone_hz=3100.0).astype(np.float32)
        first = round(start_s * SAMPLE_RATE_HZ)
        stream.noise[first : first + train.size] += train
    return stream


def _alarm_scanner(stream, *, composite: bool = True):
    bird, alarm, results = _RecordingBirdModel(), TemporalAlarmClassifier(), []
    context = (
        CompositeClassifier(
            [CompositeMember("birdnet", bird), CompositeMember("t3t4_alarm", alarm)],
            priority_labels=TemporalAlarmClassifier.PRIORITY_LABELS,
        )
        if composite
        else alarm  # routing with a single member
    )
    classifier = OmniScanClassifier(context, owned_members=[], borrowed_member_ids=frozenset())
    return _scanner([stream], results, classifier=classifier), results, bird


def _alarms(results) -> list[tuple[str, float]]:
    return [(r.classification.label, _end_s(r)) for r in results if r.classification.label in ALARM_LABELS]


@pytest.mark.asyncio
@pytest.mark.parametrize("composite", [True, False])
@pytest.mark.parametrize(
    ("template", "label", "alarm_start_s", "stops_at_s"),
    [(T3_TEMPLATE, "alarm_t3", 20.0, 32.0), (T4_TEMPLATE, "alarm_t4", 17.0, 32.0), (T3_TEMPLATE, "alarm_t3", 18.75, 30.75)],
    ids=["t3", "t4", "only_the_last_pause_is_new"],
)
async def test_an_alarm_completed_just_before_an_outage_is_detected_once(
    template, label, alarm_start_s, stops_at_s, composite
) -> None:
    stream = _stream_with_alarms((alarm_start_s, template, 3))
    scanner, results, bird = _alarm_scanner(stream, composite=composite)
    await stream.send(0, 30)
    await scanner.scan_once()
    assert _alarms(results) == []  # too short so far

    await stream.send(30, stops_at_s)
    for _ in range(3):
        await scanner.scan_once()

    assert _alarms(results) == [(label, stops_at_s)]
    if composite:
        assert bird.clip_seconds == [21.0, 3.0]  # the bird model still reads only the new part


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("alarm_end_s", "cycles", "stops_at_s"),
    [(27.0, 4, 32.5), (30.0, 3, 32.5), (31.0, 4, 32.5), (30.25, 3, 30.25), (30.25, 4, 30.25), (30.75, 4, 30.75)],
)
async def test_an_alarm_already_read_is_not_reported_again(alarm_end_s, cycles, stops_at_s) -> None:
    """Also when its last pause runs on into the new audio."""
    stream = _stream_with_alarms((alarm_end_s - 4.0 * cycles, T3_TEMPLATE, cycles))
    scanner, results, _bird = _alarm_scanner(stream)
    await stream.send(0, 30)
    await scanner.scan_once()
    assert _alarms(results) == [("alarm_t3", 30.0)]
    await stream.send(30, stops_at_s)
    for _ in range(3):
        await scanner.scan_once()
    assert len(results) == 2
    assert len(_alarms(results)) == 1


@pytest.mark.asyncio
async def test_a_new_alarm_is_reported_although_the_window_still_holds_a_longer_old_one() -> None:
    stream = _stream_with_alarms((11.0, T3_TEMPLATE, 4), (31.0, T3_TEMPLATE, 3))
    scanner, results, _bird = _alarm_scanner(stream)
    await stream.send(0, 28)
    await scanner.scan_once()
    assert len(_alarms(results)) == 1
    await stream.send(28, 43)
    await scanner.scan_once()
    assert _alarms(results)[1:] == [("alarm_t3", 43.0)]


@pytest.mark.asyncio
async def test_an_alarm_that_keeps_sounding_is_reported_again() -> None:
    stream = _stream_with_alarms((14.0, T3_TEMPLATE, 7))
    scanner, results, _bird = _alarm_scanner(stream)
    await stream.send(0, 30)
    await scanner.scan_once()
    await stream.send(30, 42)
    await scanner.scan_once()
    assert _alarms(results) == [("alarm_t3", 30.0), ("alarm_t3", 42.0)]
