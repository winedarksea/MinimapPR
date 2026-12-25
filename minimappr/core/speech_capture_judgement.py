"""The capture policy applied to one utterance: which talkers get a row, and what every row owes.

A skipped talker is still audible in every other row's clip. So each row must have nulled every
skipped talker (LCMV reports it) or it is dropped. A talker whose direction from this node is not
known cannot be nulled at all: the null would be aimed at its placeholder position.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field

from minimappr.core.speech_capture_policy import ZoneListSpeechCapturePolicy
from minimappr.core.speech_contracts import AttributionTier, CapturePolicyDecision, TrackAttribution
from minimappr.core.speech_track_attribution import SpeechTrackAttributionSet


@dataclass(frozen=True, slots=True)
class SpeechCaptureJudgement:
    captured: tuple[TrackAttribution, ...]
    # Skipped talkers that would have had a row, then untracked directions.
    skip_decisions: tuple[CapturePolicyDecision, ...]
    skipped_row_track_ids: frozenset[str | None]
    # Skipped untracked directions: they have no row, but a null can be aimed at them.
    skipped_untracked_directions: tuple[TrackAttribution, ...]
    must_null_track_ids: frozenset[str]
    unlocatable_track_ids: frozenset[str]
    row_less_skip_counts: Counter[str] = field(default_factory=Counter)

    @property
    def skips_anyone(self) -> bool:
        """Some talker in this audio may not be recorded, with or without a row of its own."""
        return bool(self.skip_decisions or self.must_null_track_ids or self.unlocatable_track_ids)

    def unnulled_track_ids(self, nulled_track_ids: Collection[str]) -> frozenset[str]:
        """Skipped talkers a row that nulled these still carries."""
        return self.must_null_track_ids - (frozenset(nulled_track_ids) - self.unlocatable_track_ids)

    def permits_row(self, track_id: str | None, nulled_track_ids: Collection[str]) -> bool:
        if None in self.skipped_row_track_ids:
            # The speech is no longer any track's, and was skipped as such: its earlier row goes too.
            return False
        return track_id not in self.skipped_row_track_ids and not self.unnulled_track_ids(nulled_track_ids)


def judge_speech_capture(
    policy: ZoneListSpeechCapturePolicy, attribution_set: SpeechTrackAttributionSet
) -> SpeechCaptureJudgement:
    """Zone geometry can take a while for elaborate zones: call it off the event loop."""
    captured, skipped, decisions = [], [], []
    for attribution in attribution_set.attributions:
        decision = policy.decide(attribution)
        if decision.capture:
            captured.append(attribution)
        else:
            skipped.append(attribution)
            decisions.append(decision)
    skipped_row_track_ids = frozenset(item.track_id for item in skipped)
    counts: Counter[str] = Counter()
    # A sub-threshold talker, or a non-speech-category track (maybe a mislabelled talker).
    for key, row_less in (
        ("sub_threshold_talkers", attribution_set.sub_threshold_attributions),
        ("non_speech_interferers", attribution_set.non_speech_interferer_attributions),
    ):
        row_less_skipped = [item for item in row_less if not policy.decide(item).capture]
        counts[key] += len(row_less_skipped)
        skipped.extend(row_less_skipped)
    untracked_skipped = []
    for direction in attribution_set.untracked_direction_attributions:
        measured = direction.tier is AttributionTier.TRACK_POSITION
        decision = policy.decide(direction) if measured else policy.decide_direction(direction)
        if not decision.capture:
            untracked_skipped.append(direction)
            decisions.append(decision)
    counts["untracked_directions"] += len(untracked_skipped)
    skipped.extend(untracked_skipped)
    return SpeechCaptureJudgement(
        captured=tuple(captured),
        skip_decisions=tuple(decisions),
        skipped_row_track_ids=skipped_row_track_ids,
        skipped_untracked_directions=tuple(untracked_skipped),
        must_null_track_ids=frozenset(item.track_id for item in skipped if item.track_id is not None),
        unlocatable_track_ids=frozenset(
            item.track_id
            for item in skipped
            if item.track_id is not None
            and item.bearing_zone_evidence is not None
            and not item.bearing_zone_evidence.has_direction
        ),
        row_less_skip_counts=+counts,
    )
