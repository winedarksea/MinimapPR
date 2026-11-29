"""S6 scoring: speech coverage, WER per talker, attribution accuracy and confidence.

Definitions (all times are scene seconds):

* **Coverage** = |truth ∩ emitted| / |truth|, truth = union of the talkers' ground-truth voiced
  spans, emitted = union of the utterances' voiced spans ``[utterance_start, utterance_end)``
  (the stricter span; the pre/post-roll clip is reported separately).
* **WER** per talker: lower-case, punctuation stripped, apostrophes dropped ("o'er" one word),
  Levenshtein over words / reference words. The talker's hypothesis is the time-ordered
  concatenation of the rows assigned to it: rows attributed to its track, or - for rows without
  a track (``node_only``) - rows whose span the talker dominates (oracle assignment, flagged).
  A scene that plays a trimmed clip scores against the best-matching *prefix* of the transcript
  (free end in the reference only), since the words after the cut were never spoken.
* **Attribution** (scored on the attributor's output, one attribution = one would-be row): an
  attribution is correct when its track is a talker who is voiced for at least
  ``min_talker_voiced_fraction`` of the utterance span; the *primary* attribution of an
  utterance (strongest overlap) is correct when it is the talker with the most voiced time in
  the span (utterances with no talker speech - VAD false alarms - are counted separately).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from minimappr.models import TranscriptRecord
from minimappr.sim.speech_scenario_chain import ChainRunResult, source_id_for_track
from minimappr.sim.speech_scenario_scenes import RenderedSpeechScene
from minimappr.sim.speech_scenario_vad_stage import SceneVadStageResult

Span = tuple[float, float]
ORACLE_ASSIGNMENT = "oracle_dominant_talker"
TRACK_ASSIGNMENT = "attributed_track"


@dataclass(frozen=True, slots=True)
class SpeechScenarioScoringConfig:
    # A row's talker must be voiced for at least this share of the utterance span.
    min_talker_voiced_fraction: float = 0.2


def merged_spans(spans: Iterable[Span]) -> list[Span]:
    merged: list[Span] = []
    for start, end in sorted((float(a), float(b)) for a, b in spans if b > a):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def total_seconds(spans: Iterable[Span]) -> float:
    return sum(end - start for start, end in merged_spans(spans))


def overlap_seconds(spans_a: Iterable[Span], spans_b: Iterable[Span]) -> float:
    a, b = merged_spans(spans_a), merged_spans(spans_b)
    covered, j = 0.0, 0
    for start, end in a:
        while j < len(b) and b[j][1] <= start:
            j += 1
        k = j
        while k < len(b) and b[k][0] < end:
            covered += max(0.0, min(end, b[k][1]) - max(start, b[k][0]))
            k += 1
    return covered


def coverage_fraction(truth_spans: Sequence[Span], emitted_spans: Sequence[Span]) -> float:
    truth_total = total_seconds(truth_spans)
    if truth_total <= 0.0:
        raise ValueError("coverage needs non-empty ground-truth speech time")
    return overlap_seconds(truth_spans, emitted_spans) / truth_total


def normalised_words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).replace("'", "").split()


@dataclass(frozen=True, slots=True)
class WordErrorRate:
    rate: float
    edits: int
    reference_words_used: int
    reference_words_total: int


def word_error_rate(reference: str, hypothesis: str, *, allow_reference_prefix: bool = False) -> WordErrorRate:
    """Word Levenshtein / reference length; with ``allow_reference_prefix`` the hypothesis is
    aligned against the reference prefix that minimises the rate (trimmed-clip scenes)."""
    reference_words, hypothesis_words = normalised_words(reference), normalised_words(hypothesis)
    # rows = reference prefix length, columns = hypothesis length.
    previous_row = list(range(len(hypothesis_words) + 1))
    final_column = [previous_row[-1]]
    for reference_index, reference_word in enumerate(reference_words, start=1):
        current_row = [reference_index]
        for hypothesis_index, hypothesis_word in enumerate(hypothesis_words, start=1):
            current_row.append(
                min(
                    previous_row[hypothesis_index] + 1,
                    current_row[hypothesis_index - 1] + 1,
                    previous_row[hypothesis_index - 1] + (reference_word != hypothesis_word),
                )
            )
        previous_row = current_row
        final_column.append(current_row[-1])
    total = len(reference_words)
    if not allow_reference_prefix or total == 0:
        return WordErrorRate(final_column[-1] / max(1, total), final_column[-1], total, total)
    # Ties go to the longer prefix so dropped final words still count when unambiguous.
    best_length = min(range(1, total + 1), key=lambda length: (final_column[length] / length, -length))
    return WordErrorRate(final_column[best_length] / best_length, final_column[best_length], best_length, total)


def record_span_seconds(record: TranscriptRecord, vad_stage: SceneVadStageResult) -> Span:
    return vad_stage.session_seconds(int(record.utterance_start_ns)), vad_stage.session_seconds(int(record.utterance_end_ns))


def talker_voiced_seconds_in(scene: RenderedSpeechScene, span: Span) -> dict[str, float]:
    return {talker.source_id: overlap_seconds(talker.voiced_spans_s, [span]) for talker in scene.talkers}


def dominant_talker(scene: RenderedSpeechScene, span: Span) -> str | None:
    voiced = talker_voiced_seconds_in(scene, span)
    best = max(voiced, key=lambda talker_id: voiced[talker_id], default=None)
    return best if best is not None and voiced[best] > 0.0 else None


def score_vad_coverage(scene: RenderedSpeechScene, vad_stage: SceneVadStageResult) -> dict:
    voiced = [(vad_stage.session_seconds(u.utterance_start_ns), vad_stage.session_seconds(u.utterance_end_ns)) for u in vad_stage.utterances]
    clips = [(vad_stage.session_seconds(u.clip_start_ns), vad_stage.session_seconds(u.clip_end_ns)) for u in vad_stage.utterances]
    truth = [span for talker in scene.talkers for span in talker.voiced_spans_s]
    talker_windows = [(talker.emission_start_s, talker.emission_end_s) for talker in scene.talkers]
    return {
        "speech_seconds": round(total_seconds(truth), 3),
        "coverage": coverage_fraction(truth, voiced),
        "coverage_with_rolls": coverage_fraction(truth, clips),
        "coverage_by_talker": {talker.source_id: coverage_fraction(talker.voiced_spans_s, voiced) for talker in scene.talkers},
        "emitted_voiced_seconds": round(total_seconds(voiced), 3),
        # Utterance time outside every talker's emission window (music, noise).
        "emitted_seconds_outside_talker_windows": round(total_seconds(voiced) - overlap_seconds(voiced, talker_windows), 3),
        "utterances": [{"start_s": round(a, 3), "end_s": round(b, 3)} for a, b in voiced],
    }


def score_attribution(
    scene: RenderedSpeechScene, vad_stage: SceneVadStageResult, run: ChainRunResult, config: SpeechScenarioScoringConfig
) -> dict:
    """Scored on the attributor's decisions (``run.attribution_sets``), not the stored rows."""
    tier_counts: dict[str, int] = {}
    attributions_with_track = attributions_correct = attributions_non_talker = 0
    primary_total = primary_correct = utterances_without_talker_speech = 0
    for utterance, attribution_set in run.attribution_sets:
        span = (vad_stage.session_seconds(utterance.utterance_start_ns), vad_stage.session_seconds(utterance.utterance_end_ns))
        duration = max(span[1] - span[0], 1e-9)
        voiced = talker_voiced_seconds_in(scene, span)
        for attribution in attribution_set.attributions:
            tier_counts[attribution.tier.value] = tier_counts.get(attribution.tier.value, 0) + 1
            source_id = source_id_for_track(attribution.track_id)
            if source_id is None:
                continue
            attributions_with_track += 1
            if source_id not in voiced:
                attributions_non_talker += 1
            elif voiced[source_id] / duration >= config.min_talker_voiced_fraction:
                attributions_correct += 1
        expected = dominant_talker(scene, span)
        if expected is None:
            utterances_without_talker_speech += 1
            continue
        primary_source = source_id_for_track(attribution_set.attributions[0].track_id)
        if primary_source is not None:
            primary_total += 1
            primary_correct += int(primary_source == expected)
    return {
        "utterances": len(run.attribution_sets),
        "rows": len(run.records),
        "tier_counts": tier_counts,
        "attributions_with_track": attributions_with_track,
        "attribution_accuracy": attributions_correct / attributions_with_track if attributions_with_track else None,
        "attributions_to_non_talker_track": attributions_non_talker,
        "primary_attribution_accuracy": primary_correct / primary_total if primary_total else None,
        "utterances_without_talker_speech": utterances_without_talker_speech,
    }


def score_transcripts(scene: RenderedSpeechScene, vad_stage: SceneVadStageResult, run: ChainRunResult, *, score_wer: bool) -> dict:
    rows_by_talker: dict[str, list[TranscriptRecord]] = {talker.source_id: [] for talker in scene.talkers}
    assignment = TRACK_ASSIGNMENT
    for record in run.records:
        source_id = source_id_for_track(record.track_id)
        if source_id is None:
            assignment = ORACLE_ASSIGNMENT
            source_id = dominant_talker(scene, record_span_seconds(record, vad_stage))
        if source_id in rows_by_talker:
            rows_by_talker[source_id].append(record)
    talkers = {}
    for talker in scene.talkers:
        rows = sorted(rows_by_talker[talker.source_id], key=lambda record: int(record.utterance_start_ns))
        hypothesis = " ".join(record.text.strip() for record in rows)
        entry: dict = {
            "rows": len(rows),
            "mean_confidence": sum(float(record.confidence or 0.0) for record in rows) / len(rows) if rows else None,
            "hypothesis": hypothesis,
        }
        if score_wer:
            wer = word_error_rate(talker.reference_transcript or "", hypothesis, allow_reference_prefix=talker.reference_truncated_by_scene)
            entry.update(
                wer=wer.rate,
                reference_words_used=wer.reference_words_used,
                reference_words_total=wer.reference_words_total,
                reference_prefix_alignment=talker.reference_truncated_by_scene,
            )
        talkers[talker.source_id] = entry
    confidences = [float(record.confidence) for record in run.records if record.confidence is not None]
    return {
        "row_to_talker_assignment": assignment,
        "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
        "talkers": talkers,
    }
