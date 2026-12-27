"""Join answers to their clips, and decide which nights are set aside for testing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import beta

from scripts.coyote_review.common import load_page_items, write_json_atomically

SPLIT_SEED = 20261225
HELD_OUT_MIN_SHARE = 0.25
HELD_OUT_MAX_SHARE = 0.5
MIN_NIGHTS_WITH_COYOTES = 2


@dataclass(frozen=True)
class LabelledClip:
    detection_id: str
    round_number: int
    night: str
    source: str
    answer: str
    start_seconds: float | None
    end_seconds: float | None
    mark_source: str | None
    excerpt_start_seconds: float
    timestamp_ns: int
    heard_full_clip: bool
    # Lower was chosen sooner within its round and source; None for clips not chosen by rank.
    selection_order: float | None


def round_numbers(data_directory: Path) -> list[int]:
    return sorted(int(path.name[5:]) for path in data_directory.glob("round*") if path.name[5:].isdigit())


def load_labelled_clips(data_directory: Path) -> list[LabelledClip]:
    clips: list[LabelledClip] = []
    for round_number in round_numbers(data_directory):
        round_directory = data_directory / f"round{round_number}"
        answers_path = round_directory / "answers.json"
        if not answers_path.exists():
            continue
        answers = json.loads(answers_path.read_text(encoding="utf-8"))
        # The page may have moved the excerpt back from the clip's end, so take what was heard.
        page_items = {i["item"]: i for i in load_page_items(round_directory)}
        for entry in json.loads((round_directory / "selection.json").read_text(encoding="utf-8"))["items"]:
            answer = answers.get(entry["item"])
            if answer is None:
                continue
            clips.append(
                LabelledClip(
                    detection_id=entry["detection_id"],
                    round_number=round_number,
                    night=entry["night"],
                    source=entry["source"],
                    answer=answer["answer"],
                    start_seconds=answer["start_seconds"],
                    end_seconds=answer["end_seconds"],
                    mark_source=answer["mark_source"],
                    excerpt_start_seconds=page_items[entry["item"]]["excerpt_start_seconds"],
                    timestamp_ns=entry["timestamp_ns"],
                    heard_full_clip=answer["heard_full_clip"],
                    selection_order=-entry["ranker_score"] if "ranker_score" in entry else entry["rank"],
                )
            )
    return clips


def choose_held_out_nights(clips: list[LabelledClip], seed: int = SPLIT_SEED) -> list[str]:
    """Whole nights, holding about a quarter of the coyotes.

    One group can call all night, so splitting by clip would test on the coyotes that were trained on.
    """
    coyotes_by_night: dict[str, int] = {}
    for clip in clips:
        coyotes_by_night[clip.night] = coyotes_by_night.get(clip.night, 0) + (clip.answer == "yes")
    coyote_nights = sorted(night for night, count in coyotes_by_night.items() if count)
    if len(coyote_nights) < MIN_NIGHTS_WITH_COYOTES:
        raise SystemExit("coyotes were confirmed on fewer than two nights, so none can be set aside for testing")
    total = sum(coyotes_by_night.values())
    generator = np.random.default_rng(seed)
    held_out: list[str] = []
    held_count = 0
    for night in generator.permutation(coyote_nights):
        if held_count >= HELD_OUT_MIN_SHARE * total:
            break
        if held_count + coyotes_by_night[night] <= HELD_OUT_MAX_SHARE * total:
            held_out.append(str(night))
            held_count += coyotes_by_night[night]
    if not held_out:
        raise SystemExit("one night holds most of the confirmed coyotes, so no fair test set can be set aside")
    quiet_nights = sorted(set(coyotes_by_night) - set(coyote_nights))
    held_out += [str(n) for n in generator.permutation(quiet_nights)[: round(HELD_OUT_MIN_SHARE * len(quiet_nights))]]
    return sorted(held_out)


def held_out_nights(data_directory: Path, clips: list[LabelledClip]) -> set[str]:
    """The split, chosen once from round 1 and then fixed: changing it later would leak test clips."""
    split_path = data_directory / "held_out_nights.json"
    if not split_path.exists():
        nights = choose_held_out_nights([clip for clip in clips if clip.round_number == 1])
        write_json_atomically(split_path, {"seed": SPLIT_SEED, "nights": nights})
    return set(json.loads(split_path.read_text(encoding="utf-8"))["nights"])


def binomial_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval, which stays honest at zero successes."""
    tail = (1.0 - confidence) / 2.0
    lower = 0.0 if successes == 0 else float(beta.ppf(tail, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1.0 - tail, successes + 1, trials - successes))
    return lower, upper


def require_complete_round(data_directory: Path, clips: list[LabelledClip], round_number: int) -> None:
    items = json.loads((data_directory / f"round{round_number}" / "selection.json").read_text(encoding="utf-8"))["items"]
    answered = sum(clip.round_number == round_number for clip in clips)
    if answered < len(items):
        raise SystemExit(f"round {round_number} is not finished: {answered} of {len(items)} answered")
