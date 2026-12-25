#!/usr/bin/env python3
"""Train a small ranker on the round-1 answers and choose about 30 more clips.

Half are the clips the ranker is least sure about, half are its strongest remaining ones, all from
bouts not heard yet. Nights set aside for testing are left out of both training and selection.
Ranker scores order clips; with this few answers they are not probabilities.

    python -m scripts.coyote_review.select_round2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from scripts.coyote_review.common import DEFAULT_DATA_DIRECTORY, load_detection_rows, night_of, write_json_atomically
from scripts.coyote_review.evidence import ClipEvidence
from scripts.coyote_review.labels import held_out_nights, load_labelled_clips, require_complete_round
from scripts.coyote_review.select_round1 import is_new_bout, load_all_evidence, selection_entry, shuffled_items

ROUND2_SEED = 20261226
UNCERTAIN_CLIP_COUNT = 15
STRONGEST_CLIP_COUNT = 15
MIN_ANSWERS_PER_CLASS = 5
EMBEDDING_COMPONENTS = 8
# Strong shrinkage: there are about as many features as confirmed coyotes.
RIDGE_PENALTY = 1.0
_PROBABILITY_FLOOR = 1e-4


def build_features(clips: list[ClipEvidence]) -> np.ndarray:
    """Standardised model evidence plus the main directions of the excerpt embeddings.

    The directions come from every scored clip, so they use no answers.
    """
    evidence = np.asarray([[c.birdnet_peak, c.birdnet_repeats, c.yamnet_howl, c.yamnet_canid] for c in clips])
    evidence = np.clip(evidence, _PROBABILITY_FLOOR, 1.0 - _PROBABILITY_FLOOR)
    log_odds = np.log(evidence / (1.0 - evidence))
    embeddings = np.stack([c.excerpt_embedding for c in clips]).astype(np.float64)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    embeddings -= embeddings.mean(axis=0)
    _, _, directions = np.linalg.svd(embeddings, full_matrices=False)
    features = np.concatenate([log_odds, embeddings @ directions[:EMBEDDING_COMPONENTS].T], axis=1)
    return (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-12)


def fit_ranker(features: np.ndarray, is_coyote: np.ndarray) -> np.ndarray:
    """Ridge logistic regression with both classes weighted equally; returns weights, bias last."""
    signs = np.where(is_coyote, 1.0, -1.0)
    sample_weights = np.where(is_coyote, 0.5 / is_coyote.sum(), 0.5 / (~is_coyote).sum()) * len(signs)
    design = np.column_stack([features, np.ones(len(features))])

    def loss(weights: np.ndarray) -> tuple[float, np.ndarray]:
        margins = signs * (design @ weights)
        value = np.sum(sample_weights * np.logaddexp(0.0, -margins)) + 0.5 * RIDGE_PENALTY * np.sum(weights[:-1] ** 2)
        slope = -(sample_weights * signs / (1.0 + np.exp(np.clip(margins, -500, 500)))) @ design
        slope[:-1] += RIDGE_PENALTY * weights[:-1]
        return float(value), slope

    result = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"ranker did not converge: {result.message}")
    return result.x


def ranker_scores(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return features @ weights[:-1] + weights[-1]


def leave_one_night_out_auc(features: np.ndarray, is_coyote: np.ndarray, nights: np.ndarray) -> float | None:
    """How well the ranker orders nights it was not trained on (0.5 is chance)."""
    scores = np.full(len(features), np.nan)
    for night in np.unique(nights):
        test = nights == night
        if is_coyote[~test].any() and (~is_coyote[~test]).any():
            scores[test] = ranker_scores(features[test], fit_ranker(features[~test], is_coyote[~test]))
    usable = ~np.isnan(scores)
    positives, negatives = int(is_coyote[usable].sum()), int((~is_coyote[usable]).sum())
    if not positives or not negatives:
        return None
    ranks = rankdata(scores[usable])
    return float((ranks[is_coyote[usable]].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def choose_round2(
    scores: np.ndarray, clips: list[ClipEvidence], heard_timestamps_ns: list[int], skipped_nights: set[str]
) -> list[tuple[int, str]]:
    """(clip index, reason) for the least certain and the strongest clips, one per unheard bout."""
    taken = list(heard_timestamps_ns)
    chosen: list[tuple[int, str]] = []
    for reason, order, count in (
        ("uncertain", np.argsort(np.abs(scores), kind="stable"), UNCERTAIN_CLIP_COUNT),
        ("strongest", np.argsort(-scores, kind="stable"), STRONGEST_CLIP_COUNT),
    ):
        added = 0
        for index in order:
            if added == count:
                break
            timestamp_ns = clips[index].timestamp_ns
            if night_of(timestamp_ns) in skipped_nights or not is_new_bout(timestamp_ns, taken):
                continue
            taken.append(timestamp_ns)
            chosen.append((int(index), reason))
            added += 1
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIRECTORY)
    arguments = parser.parse_args()
    if (arguments.data_dir / "round2" / "answers.json").exists():
        raise SystemExit("round 2 already has answers; choosing again would detach them from their clips")
    labelled = [clip for clip in load_labelled_clips(arguments.data_dir) if clip.round_number == 1]
    require_complete_round(arguments.data_dir, labelled, 1)
    set_aside = held_out_nights(arguments.data_dir, labelled)

    rows = load_detection_rows(arguments.data_dir)
    clips = load_all_evidence(arguments.data_dir, rows)
    index_by_id = {clip.detection_id: index for index, clip in enumerate(clips)}
    training = [clip for clip in labelled if clip.answer != "unsure" and clip.night not in set_aside]
    is_coyote = np.asarray([clip.answer == "yes" for clip in training], dtype=bool)
    if min(is_coyote.sum(), (~is_coyote).sum()) < MIN_ANSWERS_PER_CLASS:
        raise SystemExit(
            f"only {is_coyote.sum()} yes and {(~is_coyote).sum()} no outside the test nights; "
            f"a ranker needs at least {MIN_ANSWERS_PER_CLASS} of each"
        )
    features = build_features(clips)
    training_features = features[[index_by_id[clip.detection_id] for clip in training]]
    auc = leave_one_night_out_auc(training_features, is_coyote, np.asarray([clip.night for clip in training]))
    scores = ranker_scores(features, fit_ranker(training_features, is_coyote))
    chosen = choose_round2(scores, clips, [clip.timestamp_ns for clip in labelled], set_aside)
    entries = [
        {**selection_entry(clips[i], rows[clips[i].detection_id], source=reason, rank=None), "ranker_score": float(scores[i])}
        for i, reason in chosen
    ]
    write_json_atomically(
        arguments.data_dir / "round2" / "selection.json",
        {
            "seed": ROUND2_SEED,
            "training_yes": int(is_coyote.sum()),
            "training_no": int((~is_coyote).sum()),
            "leave_one_night_out_auc": auc,
            "items": shuffled_items(entries, 2, ROUND2_SEED),
        },
    )
    print(f"{len(entries)} clips; ranker AUC on unseen nights: {auc}")


if __name__ == "__main__":
    main()
