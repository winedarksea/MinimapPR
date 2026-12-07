#!/usr/bin/env python3
"""Live test: phones at taped positions around a tetra node play clips one at
a time over adb; the server's detections for each clip window are scored for
bearing (and elevation) against the taped truth. Range is unobservable at a
5 cm aperture, so it is not scored.

Examples:
  tetra_phone_source_bearing.py run --dry-run
  tetra_phone_source_bearing.py run --repeats 5 --volume 15
  tetra_phone_source_bearing.py run --repeats 3 --bird-sources house_finch --bird-max-clips 1 --max-clip-s 6
  tetra_phone_source_bearing.py score --log data/live_test/2026-12-07_tetra_phones/run_101500/playback.jsonl

The layout defaults to the three phones below; override with ``--layout layout.json``
(see ``tetra_phone_playback.load_layout``). Phones whose serial is not in
``adb devices`` are skipped. Only GETs are sent to the server.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIRECTORY.parents[1]
FIELD_APP_DIRECTORY = REPO_ROOT / "scripts" / "field_app"
for directory in (SCRIPT_DIRECTORY, FIELD_APP_DIRECTORY):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from tetra_bearing_math import DEFAULT_SPEED_OF_SOUND_M_S, speed_of_sound_from_temperature_m_s  # noqa: E402
from tetra_bearing_report import render_markdown_report, short_summary  # noqa: E402
from tetra_detection_scoring import (  # noqa: E402
    DEFAULT_WINDOW_POST_S, DEFAULT_WINDOW_PRE_S, LOG_RECORD_CLIP, MatchWindow, score_session,
)
from tetra_phone_playback import (  # noqa: E402
    DEFAULT_STOP_PACKAGE, LOG_RECORD_SESSION, STIMULUS_BIRD, AdbPhone, PlaybackOptions, Stimulus,
    connected_serials, load_layout, run_playback, write_pink_noise_wav,
)

DEFAULT_SERVER_URL = "http://192.168.1.250:8080"
DETECTIONS_PATH = "/api/v1/detections"
NODES_PATH = "/api/v1/nodes"
DETECTIONS_FETCH_LIMIT = 1000
HTTP_TIMEOUT_S = 10.0
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data" / "live_test"
DEFAULT_VOLUME = 15
DEFAULT_REPEATS = 3
DEFAULT_GAP_S = 4.0
DEFAULT_PLAY_MARGIN_S = 1.5
DEFAULT_LEAD_IN_S = 2.0
# Detections land after the pipeline's classification window closes.
DEFAULT_SETTLE_S = 10.0
PLAYBACK_LOG_NAME = "playback.jsonl"
SNAPSHOT_NAME = "server_snapshot.json"
RESULTS_NAME = "results.json"
REPORT_NAME = "report.md"


# ---------------------------------------------------------------- server (GET only)

def http_get_json(server_url: str, path: str) -> object:
    with urllib.request.urlopen(server_url.rstrip("/") + path, timeout=HTTP_TIMEOUT_S) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_node(server_url: str, node_id: str) -> dict:
    for node in http_get_json(server_url, NODES_PATH):
        if node.get("id") == node_id:
            return node
    raise SystemExit(f"node {node_id!r} not found at {server_url}{NODES_PATH}")


class DetectionCollector:
    """Accumulates detections across polls (the endpoint only returns recent rows)."""

    def __init__(self, server_url: str):
        self.server_url = server_url
        self.detections_by_id: dict[str, dict] = {}

    def poll(self) -> int:
        rows = http_get_json(self.server_url, f"{DETECTIONS_PATH}?limit={DETECTIONS_FETCH_LIMIT}")
        for row in rows:
            self.detections_by_id[str(row.get("id"))] = row
        return len(rows)

    def poll_tolerating_errors(self, _record: dict | None = None) -> None:
        # Mid-run polls only widen coverage; the final poll is the one that must succeed.
        try:
            self.poll()
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            print(f"warning: detection poll failed ({error}); will retry at the end", file=sys.stderr)

    @property
    def detections(self) -> list[dict]:
        return list(self.detections_by_id.values())


# ---------------------------------------------------------------- logs and outputs

def read_log(log_path: Path) -> tuple[dict | None, list[dict]]:
    header, clips = None, []
    for line in log_path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("type") == LOG_RECORD_SESSION:
            header = record
        elif record.get("type") == LOG_RECORD_CLIP:
            clips.append(record)
    return header, clips


def default_output_directory() -> Path:
    now = dt.datetime.now()
    return DEFAULT_OUTPUT_ROOT / f"{now:%Y-%m-%d}_tetra_phones" / f"run_{now:%H%M%S}"


def speed_of_sound_from_arguments(arguments: argparse.Namespace) -> float:
    if arguments.temperature_c is not None:
        return speed_of_sound_from_temperature_m_s(arguments.temperature_c)
    return arguments.speed_of_sound_m_s


def score_and_write(
    log_path: Path, output_directory: Path, node: dict, detections: list[dict], arguments: argparse.Namespace,
) -> dict:
    header, clips = read_log(log_path)
    window = MatchWindow(pre_s=arguments.window_pre_s, post_s=arguments.window_post_s)
    results = score_session(clips, detections, node, window, speed_of_sound_from_arguments(arguments))
    results["log_path"] = str(log_path)
    results["fetched_detection_count"] = len(detections)
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / SNAPSHOT_NAME).write_text(json.dumps({"node": node, "detections": detections}))
    (output_directory / RESULTS_NAME).write_text(json.dumps(results, indent=2, default=str))
    (output_directory / REPORT_NAME).write_text(render_markdown_report(results, header))
    print(short_summary(results))
    print(f"report: {output_directory / REPORT_NAME}")
    return results


# ---------------------------------------------------------------- stimuli

def bird_stimuli(arguments: argparse.Namespace) -> list[Stimulus]:
    if not arguments.bird_sources:
        return []
    from field_test_playlist import KNOWN_SOURCES, PlaylistSelection, build_playlist

    sources = tuple(source.strip() for source in arguments.bird_sources.split(",") if source.strip())
    unknown = set(sources) - set(KNOWN_SOURCES)
    if unknown:
        raise SystemExit(f"unknown --bird-sources {sorted(unknown)}; choose from {KNOWN_SOURCES}")
    selection = PlaylistSelection(
        sources=sources, name_filters=tuple(arguments.bird_only), include_ambience=False,
        maximum_clip_count=arguments.bird_max_clips, repeat_count=1,
    )
    calls = build_playlist(selection, label_table=None)
    if not calls:
        raise SystemExit("bird playlist is empty (check --bird-sources/--bird-only and the fixture caches)")
    return [
        Stimulus(STIMULUS_BIRD, call.path, call.duration_s, call.expected_common_name,
                 extra_fields={"bird_source": call.source, "expected_scientific_name": call.expected_scientific_name})
        for call in calls
    ]


# ---------------------------------------------------------------- commands

def command_run(arguments: argparse.Namespace) -> int:
    layout = load_layout(arguments.layout)
    output_directory = arguments.out or default_output_directory()
    stimuli = [] if arguments.no_pink_noise else [write_pink_noise_wav(output_directory)]
    stimuli += bird_stimuli(arguments)
    if not stimuli:
        raise SystemExit("no stimuli: drop --no-pink-noise or pass --bird-sources")
    if arguments.dry_run:
        placements = list(layout.phones)
    else:
        present = connected_serials()
        placements = [placement for placement in layout.phones if placement.serial in present]
        for placement in layout.phones:
            if placement.serial not in present:
                print(f"skipping {placement.name}: {placement.serial} not in adb devices", file=sys.stderr)
    if not placements:
        raise SystemExit("no phones available")
    phones = [AdbPhone(placement, dry_run=arguments.dry_run) for placement in placements]
    options = PlaybackOptions(
        volume=arguments.volume, repeats=arguments.repeats, gap_s=arguments.gap_s,
        play_margin_s=arguments.play_margin_s, lead_in_s=arguments.lead_in_s, maximum_clip_s=arguments.max_clip_s,
        component=arguments.component, stop_package=arguments.stop_package, dry_run=arguments.dry_run,
    )
    collector = DetectionCollector(arguments.server)
    log_path = output_directory / PLAYBACK_LOG_NAME
    run_playback(layout, phones, stimuli, options, log_path,
                 after_clip=None if arguments.dry_run else collector.poll_tolerating_errors)
    print(f"log: {log_path}")
    if arguments.no_score:
        return 0
    if not arguments.dry_run:
        print(f"waiting {arguments.settle_s:.0f} s for the last detections to land ...")
        time.sleep(arguments.settle_s)
    collector.poll()
    node = fetch_node(arguments.server, layout.node_id)
    score_and_write(log_path, output_directory, node, collector.detections, arguments)
    return 0


def command_score(arguments: argparse.Namespace) -> int:
    header, _clips = read_log(arguments.log)
    node_id = arguments.node_id or (header or {}).get("node_id") or load_layout(None).node_id
    if arguments.snapshot:
        snapshot = json.loads(arguments.snapshot.read_text())
        node, detections = snapshot["node"], snapshot["detections"]
    else:
        collector = DetectionCollector(arguments.server)
        collector.poll()
        node, detections = fetch_node(arguments.server, node_id), collector.detections
    output_directory = arguments.out or arguments.log.parent / f"rescore_{dt.datetime.now():%H%M%S}"
    score_and_write(arguments.log, output_directory, node, detections, arguments)
    return 0


def add_scoring_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--server", default=DEFAULT_SERVER_URL)
    parser.add_argument("--window-pre-s", type=float, default=DEFAULT_WINDOW_PRE_S, help="detections from clip start minus this")
    parser.add_argument("--window-post-s", type=float, default=DEFAULT_WINDOW_POST_S, help="... to clip end plus this")
    parser.add_argument("--speed-of-sound-m-s", type=float, default=DEFAULT_SPEED_OF_SOUND_M_S)
    parser.add_argument("--temperature-c", type=float, help="derive the speed of sound from air temperature instead")
    parser.add_argument("--out", type=Path, help="output directory")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subcommands = parser.add_subparsers(dest="command", required=True)

    run = subcommands.add_parser("run", help="play clips on the phones, then score")
    add_scoring_arguments(run)
    run.add_argument("--layout", type=Path, help="layout JSON overriding the baked-in phones/node")
    run.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="plays of each stimulus per phone")
    run.add_argument("--volume", type=int, default=DEFAULT_VOLUME, help="music-stream volume index (7a: 0..25); clamped per phone")
    run.add_argument("--gap-s", type=float, default=DEFAULT_GAP_S, help="silence between clips")
    run.add_argument("--play-margin-s", type=float, default=DEFAULT_PLAY_MARGIN_S, help="extra play time for player launch latency")
    run.add_argument("--lead-in-s", type=float, default=DEFAULT_LEAD_IN_S)
    run.add_argument("--max-clip-s", type=float, help="stop longer clips after this many seconds")
    run.add_argument("-n", "--component", help="explicit player component for am start -n (pkg/activity)")
    run.add_argument("--stop-package", default=DEFAULT_STOP_PACKAGE, help="package force-stopped after each clip ('' to skip)")
    run.add_argument("--no-pink-noise", action="store_true", help="skip the generated 1 s pink-noise burst")
    run.add_argument("--bird-sources", default="", help="comma list of field_test_playlist sources to add (e.g. house_finch,fixtures)")
    run.add_argument("--bird-only", action="append", default=[], help="keep bird clips whose file or species contains this")
    run.add_argument("--bird-max-clips", type=int, help="first N bird clips")
    run.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S, help="wait before the final detection poll")
    run.add_argument("--no-score", action="store_true", help="only play and log")
    run.add_argument("--dry-run", action="store_true", help="no adb; virtual clock")
    run.set_defaults(handler=command_run)

    score = subcommands.add_parser("score", help="re-score an existing playback log")
    add_scoring_arguments(score)
    score.add_argument("--log", type=Path, required=True)
    score.add_argument("--snapshot", type=Path, help=f"saved {SNAPSHOT_NAME} instead of fetching from the server")
    score.add_argument("--node-id", help="default: the log header's node_id")
    score.set_defaults(handler=command_score)
    return parser


def main() -> int:
    arguments = build_parser().parse_args()
    return arguments.handler(arguments)


if __name__ == "__main__":
    sys.exit(main())
