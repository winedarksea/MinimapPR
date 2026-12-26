"""Keeps the audio of possible coyotes, and of a few random clips, for review and training.

Asked once per classified clip, before reporting decides about it: a clip merged into an
earlier report counts like any other. The audio stays in memory; only the evidence
store's background writer touches the disk (``evidence_clip_store.py``).

A candidate is judged as a coyote, not by the label that won: a label whose audio is
never stored must not cost a faint howl. YAMNet's idea of speech does not
count either (owner's decision: not accurate enough to drop recordings). What still bars
a candidate: the global audio opt-out, retention rules for coyotes, exclusion zones, and
speech the speech pipeline itself found where it may not be kept.

A random clip replaces nothing, so it has to pass every rule of alert evidence.
"""

from __future__ import annotations

import heapq
import logging
import random
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from minimappr.classifiers.coyote_score import COYOTE_LABEL, coyote_score_from_features
from minimappr.core.coyote_candidate_config import COYOTE_CANDIDATE_CATEGORY, COYOTE_RANDOM_SAMPLE_CATEGORY

if TYPE_CHECKING:
    from minimappr.core.classification import ClassifiedResult
    from minimappr.core.fusion_node import FusionNode
    from minimappr.core.fusion_stage_carriers import LocalizedCandidate

logger = logging.getLogger(__name__)

# What the retention policy is asked about a candidate: the score is BirdNET's.
_CANDIDATE_RETENTION_CLASSIFIER = "birdnet"


@dataclass(slots=True)
class _NightlyRandomDraws:
    """The highest draws of the night. Spares the store a question per clip; after a restart
    the store's own quota, which ranks by the same draws, corrects it."""

    period: str = ""
    kept: list[float] = field(default_factory=list)

    def would_keep(self, draw: float, *, period: str, max_draws: int) -> bool:
        if period != self.period:
            self.period, self.kept = period, []
        return max_draws > 0 and (len(self.kept) < max_draws or draw > self.kept[0])

    def keep(self, draw: float, *, max_draws: int) -> None:
        heapq.heappush(self.kept, draw)
        while len(self.kept) > max_draws:
            heapq.heappop(self.kept)


class CoyoteCandidateRecorder:
    def __init__(self, host: "FusionNode", *, draw_random: Any = random.random) -> None:
        self._host = host
        self._draw_random = draw_random
        self._random_draws = _NightlyRandomDraws()
        self.clips_scored = 0
        self.clips_without_score = 0
        self.candidates_seen = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "clips_scored": self.clips_scored,
            "clips_without_score": self.clips_without_score,
            "candidates_seen": self.candidates_seen,
        }

    def consider(self, **call: Any) -> None:
        """``call``: the keywords of ``AlertEvidenceRecorder.capture``. Never waits for anything."""
        try:
            self._consider(**call)
        except Exception:  # noqa: BLE001 - training material must never cost the detection
            logger.exception("coyote candidates: clip not considered")

    def _consider(
        self, *, product: "LocalizedCandidate", classified: "ClassifiedResult", audio_quality: dict[str, Any], **call: Any
    ) -> None:
        settings = self._host.settings
        score = coyote_score_from_features(classified.classification.features)
        if score is None:
            self.clips_without_score += 1
        else:
            self.clips_scored += 1
        call = {"product": product, "classified": classified, "audio_quality": audio_quality, **call}
        if score is not None and score >= settings.coyote_candidate_min_score:
            self.candidates_seen += 1
            self._keep_candidate(score, call)
        else:
            self._maybe_keep_random(product.candidate.event_time_ns, call)

    def _keep_candidate(self, score: float, call: dict[str, Any]) -> None:
        settings = self._host.settings
        if settings.coyote_candidate_clips_per_night <= 0 or settings.snippet_retention_seconds <= 0:
            return
        recorder = self._host.alert_evidence
        # Asked again at the write, with the zones as they are then.
        heard = recorder.capture(**call, suppressed_by_zone=False, category=COYOTE_CANDIDATE_CATEGORY)
        audio = heard.audio or recorder.hold_audio(
            product=call["product"], classified=call["classified"], audio_quality=call["audio_quality"]
        )
        if audio is None:
            return
        candidate = replace(
            heard,
            label=COYOTE_LABEL,
            label_category=self._host.taxonomy_provider.category_for_label(COYOTE_LABEL),
            label_confidence=score,
            retention_context={**heard.retention_context, "classifier": _CANDIDATE_RETENTION_CLASSIFIER},
            audio=audio,
            audio_withheld_reason=None,
            contains_speech=False,
        )
        recorder.clips.submit(recorder.request_for(candidate, category=COYOTE_CANDIDATE_CATEGORY, score=score))

    def _maybe_keep_random(self, event_time_ns: int, call: dict[str, Any]) -> None:
        policy = self._host.settings.evidence_clip_config().policy_for(COYOTE_RANDOM_SAMPLE_CATEGORY)
        draw = self._draw_random()
        if not self._random_draws.would_keep(
            draw, period=policy.quota_period(event_time_ns), max_draws=policy.max_clips_per_period
        ):
            return
        recorder = self._host.alert_evidence
        heard = recorder.capture(**call, suppressed_by_zone=False, category=COYOTE_RANDOM_SAMPLE_CATEGORY)
        if heard.audio is None:
            return
        self._random_draws.keep(draw, max_draws=policy.max_clips_per_period)
        recorder.clips.submit(recorder.request_for(heard, category=COYOTE_RANDOM_SAMPLE_CATEGORY, score=draw))
