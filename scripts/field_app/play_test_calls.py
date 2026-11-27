#!/usr/bin/env python3
"""Play the known test calls from the Mac speakers and log what played when.

Each clip goes through ``afplay`` at a fixed Mac output volume (set with
``osascript``, restored afterwards), with a silent gap between clips so a
3 s classification window never straddles two species. Every clip is logged
as one JSONL record with its Mac wall-clock start/end (``time.time()``,
seconds since the epoch) and expected species, which ``score_session.py``
matches against the phones' detections.

Examples:
  play_test_calls.py --dry-run
  play_test_calls.py --sources fixtures --volume 40 --gap-s 5
  play_test_calls.py --only amro --only wtsp --repeat 3 --log data/field_app/robin.jsonl
  play_test_calls.py --sources call_spacing --gap-s 5   # after build_call_spacing_fixtures.py

Standard library only; macOS only for real playback.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from birdnet_v3_label_lookup import REPO_ROOT, load_birdnet_v3_label_table, resolve_label_csv_path
from field_test_playlist import ALL_SOURCES, KNOWN_SOURCES, PlayableCall, PlaylistSelection, build_playlist

DEFAULT_GAP_S = 4.0
DEFAULT_LEAD_IN_S = 2.0
DEFAULT_VOLUME_PERCENT = 50
MAXIMUM_VOLUME_PERCENT = 100
# afplay normally returns within the clip length plus well under a second.
AFPLAY_TIMEOUT_MARGIN_S = 10.0
DEFAULT_LOG_DIRECTORY = REPO_ROOT / "data" / "field_app"
LOG_RECORD_SESSION = "playback_session"
LOG_RECORD_CLIP = "clip"


def read_output_volume_percent() -> int | None:
    try:
        output = subprocess.run(
            ["osascript", "-e", "output volume of (get volume settings)"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        return int(output)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def set_output_volume_percent(volume_percent: int) -> None:
    subprocess.run(["osascript", "-e", f"set volume output volume {volume_percent}"], check=True, timeout=10)


@dataclass(frozen=True)
class PlaybackOptions:
    volume_percent: int
    gap_s: float
    lead_in_s: float
    maximum_clip_s: float | None
    dry_run: bool


def played_duration_s(call: PlayableCall, maximum_clip_s: float | None) -> float:
    return call.duration_s if maximum_clip_s is None else min(call.duration_s, maximum_clip_s)


def afplay_command(call: PlayableCall, maximum_clip_s: float | None) -> list[str]:
    command = ["afplay", str(call.path)]
    if maximum_clip_s is not None and call.duration_s > maximum_clip_s:
        command += ["-t", f"{maximum_clip_s:.3f}"]
    return command


def play_playlist(
    playlist: list[PlayableCall],
    options: PlaybackOptions,
    log_path: Path,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    run: Callable[..., object] = subprocess.run,
) -> list[dict]:
    """Play (or, with ``dry_run``, simulate on a virtual clock) and log each clip.

    Dry runs advance a virtual clock instead of sleeping, so the log shows the
    exact schedule a real run would produce.
    """
    virtual_time_s = clock()
    records: list[dict] = []

    def now() -> float:
        return virtual_time_s if options.dry_run else clock()

    def wait(seconds: float) -> None:
        nonlocal virtual_time_s
        if options.dry_run:
            virtual_time_s += seconds
        else:
            sleep(seconds)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    previous_volume = None if options.dry_run else read_output_volume_percent()
    with log_path.open("a") as log:
        header = {
            "type": LOG_RECORD_SESSION,
            "mac_host": socket.gethostname(),
            "started_mac_time_s": now(),
            "volume_percent": options.volume_percent,
            "gap_s": options.gap_s,
            "clip_count": len(playlist),
            "dry_run": options.dry_run,
        }
        log.write(json.dumps(header) + "\n")
        try:
            if not options.dry_run:
                set_output_volume_percent(options.volume_percent)
            wait(options.lead_in_s)
            for index, call in enumerate(playlist):
                duration_s = played_duration_s(call, options.maximum_clip_s)
                started_s = now()
                if options.dry_run:
                    wait(duration_s)
                else:
                    run(afplay_command(call, options.maximum_clip_s), check=True, timeout=duration_s + AFPLAY_TIMEOUT_MARGIN_S)
                ended_s = now()
                record = {
                    "type": LOG_RECORD_CLIP,
                    "index": index,
                    **call.to_log_fields(),
                    "played_duration_s": duration_s,
                    "mac_start_s": started_s,
                    "mac_end_s": ended_s,
                    "volume_percent": options.volume_percent,
                    "dry_run": options.dry_run,
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
                records.append(record)
                print(f"[{index + 1}/{len(playlist)}] {call.name} ({call.expected_common_name or call.role}) {duration_s:.1f} s")
                if index + 1 < len(playlist):
                    wait(options.gap_s)
        finally:
            if previous_volume is not None:
                set_output_volume_percent(previous_volume)
    return records


def add_playlist_arguments(parser: argparse.ArgumentParser) -> None:
    """Shared with two_phone_session_e2e.py so its --play-calls flow takes the same filters."""
    group = parser.add_argument_group("playlist")
    group.add_argument("--sources", default=",".join(ALL_SOURCES), help=f"comma list of {', '.join(KNOWN_SOURCES)} (call_spacing is opt-in)")
    group.add_argument("--only", action="append", default=[], help="keep clips whose file or species contains this (repeatable)")
    group.add_argument("--no-ambience", action="store_true", help="skip ambience clips")
    group.add_argument("--max-clips", type=int, help="first N clips of the filtered catalogue")
    group.add_argument("--repeat", type=int, default=1, help="play the playlist this many times")
    group.add_argument("--shuffle-seed", type=int, help="shuffle each repeat with this seed")
    group.add_argument("--gap-s", type=float, default=DEFAULT_GAP_S, help="silence between clips")
    group.add_argument("--lead-in-s", type=float, default=DEFAULT_LEAD_IN_S, help="silence before the first clip")
    group.add_argument("--max-clip-s", type=float, help="truncate longer clips (Bluefin snippets run up to 30 s)")
    group.add_argument("--volume", type=int, default=DEFAULT_VOLUME_PERCENT, help="Mac output volume 0-100")
    group.add_argument("--labels-csv", type=Path, help="BirdNET V3 labels CSV (default: data/models/birdnet_v3 in this or the main checkout)")
    group.add_argument("--bluefin-dir", type=Path, help="bluefin_bird_snippets_v1 cache directory")
    group.add_argument("--call-spacing-dir", type=Path, help="call_spacing_v1 cache directory (build_call_spacing_fixtures.py output)")


def playlist_from_arguments(arguments: argparse.Namespace) -> list[PlayableCall]:
    sources = tuple(source.strip() for source in arguments.sources.split(",") if source.strip())
    unknown = set(sources) - set(KNOWN_SOURCES)
    if unknown:
        raise SystemExit(f"unknown --sources {sorted(unknown)}; choose from {KNOWN_SOURCES}")
    labels_path = resolve_label_csv_path(arguments.labels_csv)
    label_table = load_birdnet_v3_label_table(labels_path) if labels_path else None
    if label_table is None:
        print("note: BirdNET V3 labels CSV not found; expected label_id will be null (scoring falls back to names)", file=sys.stderr)
    selection = PlaylistSelection(
        sources=sources,
        name_filters=tuple(arguments.only),
        include_ambience=not arguments.no_ambience,
        maximum_clip_count=arguments.max_clips,
        repeat_count=arguments.repeat,
        shuffle_seed=arguments.shuffle_seed,
    )
    return build_playlist(selection, label_table, arguments.bluefin_dir, getattr(arguments, "call_spacing_dir", None))


def playback_options_from_arguments(arguments: argparse.Namespace, dry_run: bool) -> PlaybackOptions:
    if not 0 <= arguments.volume <= MAXIMUM_VOLUME_PERCENT:
        raise SystemExit(f"--volume must be 0-{MAXIMUM_VOLUME_PERCENT}")
    return PlaybackOptions(
        volume_percent=arguments.volume,
        gap_s=arguments.gap_s,
        lead_in_s=arguments.lead_in_s,
        maximum_clip_s=arguments.max_clip_s,
        dry_run=dry_run,
    )


def default_log_path(label: str) -> Path:
    return DEFAULT_LOG_DIRECTORY / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{label}_playback.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_playlist_arguments(parser)
    parser.add_argument("--dry-run", action="store_true", help="print and log the schedule without playing")
    parser.add_argument("--list", action="store_true", help="print the playlist and exit (no log)")
    parser.add_argument("--label", default="calls")
    parser.add_argument("--log", type=Path, help="JSONL log path (default data/field_app/<time>_<label>_playback.jsonl)")
    arguments = parser.parse_args()

    playlist = playlist_from_arguments(arguments)
    if not playlist:
        print("playlist is empty (check --sources/--only, that the Bluefin bundle is fetched, and that build_call_spacing_fixtures.py has run)", file=sys.stderr)
        return 1
    if arguments.list:
        for call in playlist:
            label = f"#{call.expected_label_id}" if call.expected_label_id is not None else "#?"
            calls = f" {call.expected_call_count} calls" if call.expected_call_count is not None else ""
            print(f"{call.source:12s} {call.role:9s} {call.duration_s:5.1f} s  {call.name:40s} {call.expected_common_name or '-'} {label}{calls}")
        return 0
    options = playback_options_from_arguments(arguments, dry_run=arguments.dry_run)
    log_path = arguments.log or default_log_path(arguments.label)
    play_playlist(playlist, options, log_path)
    print(f"log: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
