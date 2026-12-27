#!/usr/bin/env python3
"""Cut the labelled calls out of their clips, in the layout ``train_drone_head.py --promoted-dir`` reads.

    training_crops/train/<id>.wav + .json      pass this folder as --promoted-dir
    training_crops/held_out/<id>.wav + .json   whole nights kept for testing: never train on it

Only the marked seconds are saved: promoting a clip on the server labels all 30 seconds coyote, and
most of that is wind. A "no" clip gives the seconds that were actually heard, as ambient. "Unsure"
clips are skipped. If there are too many "no" clips, those most like a coyote are kept first.

Only held_out/ is a fair test. The trainer splits each label by night on its own, so it can train on
other sounds of a night it tests on, and the scores it reports will look too good.

Audio is cut from the original recording, not the cleaned-up listening copy.

    python -m scripts.coyote_review.export_training_crops

``--all-nights`` writes training_crops/all/ instead, for the model that ships: every night, and every
"no" clip, whole where all of it was heard. Judge that recipe by leaving nights out, never on these clips.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile

from scripts.coyote_review.answers import ANSWERS, POSITIVE_ANSWER_LABELS
from scripts.coyote_review.common import COYOTE_LABEL, DEFAULT_DATA_DIRECTORY, EXCERPT_SECONDS, write_json_atomically
from scripts.coyote_review.labels import (
    LabelledClip,
    binomial_interval,
    held_out_nights,
    load_labelled_clips,
    require_complete_round,
)

# YAMNet needs one full 0.96 s frame; a shorter mark is widened around its middle.
MIN_CROP_SECONDS = 1.0
MAX_NEGATIVE_CROPS = 40
FAIR_TEST_NOTE = (
    "Only held_out/ is a fair test. train_drone_head.py keeps a night's calls in one part, but can train on that "
    "night's other sounds, so the scores it reports itself will be too good."
)


def crop_bounds(
    clip: LabelledClip, duration_seconds: float, whole_negatives: bool = False
) -> tuple[float, float]:
    if whole_negatives and clip.answer == "no" and clip.heard_full_clip:
        return 0.0, duration_seconds
    if clip.answer in POSITIVE_ANSWER_LABELS and clip.start_seconds is not None and clip.end_seconds is not None:
        start, end = clip.start_seconds, clip.end_seconds
    else:
        start, end = clip.excerpt_start_seconds, clip.excerpt_start_seconds + EXCERPT_SECONDS
    missing = max(0.0, MIN_CROP_SECONDS - (end - start))
    start = max(0.0, start - missing / 2.0)
    end = min(duration_seconds, max(end + missing / 2.0, start + MIN_CROP_SECONDS))
    return min(start, max(0.0, end - MIN_CROP_SECONDS)), end


def export_clip(clip: LabelledClip, clip_path: Path, output_directory: Path, whole_negatives: bool = False) -> None:
    samples, sample_rate_hz = soundfile.read(str(clip_path), dtype="int16", always_2d=True)
    start, end = crop_bounds(clip, len(samples) / sample_rate_hz, whole_negatives)
    output_directory.mkdir(parents=True, exist_ok=True)
    soundfile.write(
        str(output_directory / f"{clip.detection_id}.wav"),
        samples[round(start * sample_rate_hz) : round(end * sample_rate_hz)],
        sample_rate_hz,
        subtype="PCM_16",
    )
    write_json_atomically(
        output_directory / f"{clip.detection_id}.json",
        {
            "schema_version": 1,
            "detection_id": clip.detection_id,
            "audio_filename": f"{clip.detection_id}.wav",
            "training": {
                "label": POSITIVE_ANSWER_LABELS.get(clip.answer, COYOTE_LABEL),
                "label_category": "mechanical" if clip.answer == "drone" else "wildlife",
                # The loader files a negative example of any label under "ambient".
                "example_kind": "positive" if clip.answer in POSITIVE_ANSWER_LABELS else "negative",
            },
            "detection": {"timestamp_ns": clip.timestamp_ns},
            "crop": {
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "mark_source": clip.mark_source if clip.answer in POSITIVE_ANSWER_LABELS else "excerpt",
                "night": clip.night,
                "review_round": clip.round_number,
                "review_source": clip.source,
            },
        },
    )


def hardest_first(clip: LabelledClip) -> tuple[int, float]:
    """Order for keeping "no" clips: the ranker's picks, then round 1's strongest, then random ones."""
    if clip.source == "random":
        return 2, 0.0
    return (0 if clip.round_number > 1 else 1), clip.selection_order or 0.0


def negatives_to_keep(clips: list[LabelledClip]) -> tuple[list[LabelledClip], list[LabelledClip]]:
    """(kept, left out)"""
    ordered = sorted((clip for clip in clips if clip.answer == "no"), key=hardest_first)
    return ordered[:MAX_NEGATIVE_CROPS], ordered[MAX_NEGATIVE_CROPS:]


def print_summary(clips: list[LabelledClip]) -> None:
    counts = {answer: sum(clip.answer == answer for clip in clips) for answer in ANSWERS}
    print("answers:", counts)
    random_clips = [clip for clip in clips if clip.source == "random"]
    if random_clips:
        real = sum(clip.answer == "yes" for clip in random_clips)
        possible = real + sum(clip.answer == "unsure" for clip in random_clips)
        low, _ = binomial_interval(real, len(random_clips))
        _, high = binomial_interval(possible, len(random_clips))
        print(
            f"random sample: {real} yes and {possible - real} unsure of {len(random_clips)}; real share of the server's "
            f"coyote detections is between {low:.0%} and {high:.0%} (95 %, counting unsure either way)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIRECTORY)
    parser.add_argument("--summary-only", action="store_true", help="print the counts and write nothing")
    parser.add_argument("--all-nights", action="store_true", help="every night and every \"no\" clip, for the final model")
    arguments = parser.parse_args()
    clips = load_labelled_clips(arguments.data_dir)
    print_summary(clips)
    if arguments.summary_only:
        return
    require_complete_round(arguments.data_dir, clips, 1)
    output_root = arguments.data_dir / "training_crops"
    if output_root.exists():
        raise SystemExit(f"{output_root} exists; move it away first so old crops cannot mix with new ones")
    if arguments.all_nights:
        labelled = [clip for clip in clips if clip.answer != "unsure"]
        for clip in labelled:
            clip_path = arguments.data_dir / "clips" / f"{clip.detection_id}.wav"
            export_clip(clip, clip_path, output_root / "all", whole_negatives=True)
        print(f"all: {len(labelled)} crops written")
        return
    set_aside = held_out_nights(arguments.data_dir, clips)
    parts = {
        "train": [clip for clip in clips if clip.night not in set_aside],
        "held_out": [clip for clip in clips if clip.night in set_aside],
    }
    for part, part_clips in parts.items():
        positives = [clip for clip in part_clips if clip.answer in POSITIVE_ANSWER_LABELS]
        negatives, left_out = negatives_to_keep(part_clips)
        for clip in positives + negatives:
            export_clip(clip, arguments.data_dir / "clips" / f"{clip.detection_id}.wav", output_root / part)
        print(f"{part}: {len(positives)} coyote or drone and {len(negatives)} other crops written")
        if left_out:
            names = ", ".join(f"{clip.detection_id} (round {clip.round_number}, {clip.source})" for clip in left_out)
            print(f"{part}: {len(left_out)} \"no\" clips left out, over the limit of {MAX_NEGATIVE_CROPS}: {names}")
    print(FAIR_TEST_NOTE)


if __name__ == "__main__":
    main()
