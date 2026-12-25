#!/usr/bin/env python3
"""Cut the labelled calls out of their clips, in the layout ``train_drone_head.py --promoted-dir`` reads.

    training_crops/train/<id>.wav + .json      pass this folder as --promoted-dir
    training_crops/held_out/<id>.wav + .json   whole nights kept for testing: never train on it

Only the marked seconds are saved: promoting a clip on the server labels all 30 seconds coyote, and
most of that is wind. A "no" clip gives the seconds that were actually heard, as ambient. "Unsure"
clips are skipped. Audio is cut from the original recording, not the cleaned-up listening copy.

    python -m scripts.coyote_review.export_training_crops
"""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile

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


def crop_bounds(clip: LabelledClip, duration_seconds: float) -> tuple[float, float]:
    if clip.answer == "yes" and clip.start_seconds is not None and clip.end_seconds is not None:
        start, end = clip.start_seconds, clip.end_seconds
    else:
        start, end = clip.excerpt_start_seconds, clip.excerpt_start_seconds + EXCERPT_SECONDS
    missing = max(0.0, MIN_CROP_SECONDS - (end - start))
    start = max(0.0, start - missing / 2.0)
    end = min(duration_seconds, max(end + missing / 2.0, start + MIN_CROP_SECONDS))
    return min(start, max(0.0, end - MIN_CROP_SECONDS)), end


def export_clip(clip: LabelledClip, clip_path: Path, output_directory: Path) -> None:
    samples, sample_rate_hz = soundfile.read(str(clip_path), dtype="int16", always_2d=True)
    start, end = crop_bounds(clip, len(samples) / sample_rate_hz)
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
                "label": COYOTE_LABEL,
                "label_category": "wildlife",
                # The loader files a negative example of any label under "ambient".
                "example_kind": "positive" if clip.answer == "yes" else "negative",
            },
            "detection": {"timestamp_ns": clip.timestamp_ns},
            "crop": {
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "mark_source": clip.mark_source if clip.answer == "yes" else "excerpt",
                "night": clip.night,
                "review_round": clip.round_number,
                "review_source": clip.source,
            },
        },
    )


def print_summary(clips: list[LabelledClip]) -> None:
    counts = {answer: sum(clip.answer == answer for clip in clips) for answer in ("yes", "no", "unsure")}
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
    arguments = parser.parse_args()
    clips = load_labelled_clips(arguments.data_dir)
    print_summary(clips)
    if arguments.summary_only:
        return
    require_complete_round(arguments.data_dir, clips, 1)
    set_aside = held_out_nights(arguments.data_dir, clips)
    output_root = arguments.data_dir / "training_crops"
    if output_root.exists():
        raise SystemExit(f"{output_root} exists; move it away first so old crops cannot mix with new ones")
    written = {"train": {"yes": 0, "no": 0}, "held_out": {"yes": 0, "no": 0}}
    for clip in clips:
        part = "held_out" if clip.night in set_aside else "train"
        if clip.answer == "unsure" or (clip.answer == "no" and written[part]["no"] >= MAX_NEGATIVE_CROPS):
            continue
        export_clip(clip, arguments.data_dir / "clips" / f"{clip.detection_id}.wav", output_root / part)
        written[part][clip.answer] += 1
    print("crops written:", written)


if __name__ == "__main__":
    main()
