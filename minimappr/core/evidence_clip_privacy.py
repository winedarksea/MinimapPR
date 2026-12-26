"""Speech that the speech pipeline may not keep stays out of evidence clips too.

An evidence clip is raw audio in which no talker can be silenced, so one talker who must
not be recorded bars the whole clip. Only the speech pipeline says so, while it runs: it
has its own detector of speech and knows the zones. When it keeps text only
(``speech_audio_retention_enabled`` off), all speech it hears is barred. A classifier's speech label bars nothing (owner's
decision: YAMNet is not accurate enough, and real bird clips were lost to it).

The pipeline judges later than the alert rules, so what it bars is remembered here for
clips not yet written, and taken out of clips already saved. That goes for every clip,
whatever its label.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from minimappr.core.evidence_clip_config import NANOSECONDS_PER_SECOND
from minimappr.core.speech_contracts import SpeechUtterance

if TYPE_CHECKING:
    from minimappr.core.heard_call_evidence import HeardCallEvidence

# Enough for the calls a grace window can hold; older spans no longer concern a clip not yet saved.
REMEMBERED_BARRED_SPANS = 1_000

BARRED_BY_SPEECH_PIPELINE = "skip_barred_by_speech_pipeline"


@dataclass(frozen=True, slots=True)
class _BarredSpan:
    node_id: str
    start_ns: int
    end_ns: int


class BarredSpeechSpans:
    def __init__(self) -> None:
        self._spans: deque[_BarredSpan] = deque(maxlen=REMEMBERED_BARRED_SPANS)

    def add(self, utterance: SpeechUtterance) -> None:
        self._spans.append(
            _BarredSpan(utterance.node_id, utterance.utterance_start_ns, utterance.utterance_end_ns)
        )

    def withheld_reason(self, evidence: "HeardCallEvidence") -> str | None:
        start_ns, end_ns = _clip_reach_ns(evidence)
        barred = any(
            evidence.source_node_id in (None, span.node_id) and span.start_ns <= end_ns and span.end_ns >= start_ns
            for span in self._spans
        )
        return BARRED_BY_SPEECH_PIPELINE if barred else None


def _clip_reach_ns(evidence: "HeardCallEvidence") -> tuple[int, int]:
    """Everything the clip may contain."""
    clip_ns = int(evidence.audio.duration_seconds * NANOSECONDS_PER_SECOND) if evidence.audio is not None else 1
    return evidence.event_time_ns - clip_ns, evidence.event_time_ns + clip_ns
