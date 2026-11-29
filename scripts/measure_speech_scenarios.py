#!/usr/bin/env python
"""Measure the speech chain on the simulated room scenes (S6 qualification).

Renders (cached) ``minimappr-sim/scenarios/room/{room_two_talkers,room_talker_and_music}.toml``
with ``--stems``, streams each mixture through the real S1 Silero VAD scanner over a
``MultiSensorBuffer``, then runs S5 attribution (ground-truth tracks injected:
``track_position`` / ``node_bearing``; plus ``node_only``), every extraction method and S2
Moonshine STT. Prints a table and writes the full JSON report.

    PYTHONPATH=$PWD python scripts/measure_speech_scenarios.py \\
        --moonshine-cache /path/to/data/models/huggingface --out /tmp/speech_report.json

Needs the Silero model (``scripts/fetch_silero_vad.py``) and the simulator binary
(``$MINIMAPPR_SIM_BINARY`` or ``target/release/minimappr-sim``). Without a Moonshine snapshot,
rows are made with a stub engine and WER is not scored.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minimappr.config import Settings  # noqa: E402
from minimappr.classifiers.silero_vad import SileroVadModel, resolve_silero_vad_model_path  # noqa: E402
from minimappr.sim.separation.separation_scene_rendering import resolve_sim_binary  # noqa: E402
from minimappr.sim.speech_scenario_chain import ATTRIBUTION_MODES, EXTRACTION_METHODS, FixedTextSpeechToTextEngine  # noqa: E402
from minimappr.sim.speech_scenario_measurement import (  # noqa: E402
    DEFAULT_SPEECH_SCENE_CACHE_DIRECTORY,
    REPORT_SCHEMA_VERSION,
    SpeechScenarioMeasurementConfig,
    build_local_moonshine_engine,
    find_moonshine_cache_directory,
    format_speech_report_table,
    measure_speech_scene,
)
from minimappr.sim.speech_scenario_scenes import ROOM_SPEECH_SCENE_IDS, render_and_load_room_scene  # noqa: E402

DEFAULT_MOONSHINE_CACHE_CANDIDATES = (REPO_ROOT / "data" / "models" / "huggingface",)


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", nargs="+", default=list(ROOM_SPEECH_SCENE_IDS), choices=ROOM_SPEECH_SCENE_IDS)
    parser.add_argument("--vad-gains-db", nargs="+", type=float, default=list(SpeechScenarioMeasurementConfig().vad_input_gain_conditions_db))
    parser.add_argument("--attribution-modes", nargs="+", default=list(ATTRIBUTION_MODES), choices=ATTRIBUTION_MODES)
    parser.add_argument("--extraction-methods", nargs="+", default=list(EXTRACTION_METHODS), choices=EXTRACTION_METHODS)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_SPEECH_SCENE_CACHE_DIRECTORY, help="rendered bundle cache")
    parser.add_argument("--moonshine-cache", type=Path, action="append", default=[], help="HF cache holding the Moonshine snapshot (repeatable)")
    parser.add_argument("--no-stt", action="store_true", help="stub STT: coverage and attribution only")
    parser.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    return parser.parse_args(argv)


async def run(arguments: argparse.Namespace) -> dict:
    vad_model = SileroVadModel(resolve_silero_vad_model_path().path)
    stt_engine, score_wer, stt_description = FixedTextSpeechToTextEngine(), False, "stub (--no-stt)"
    if not arguments.no_stt:
        cache = find_moonshine_cache_directory([*arguments.moonshine_cache, *DEFAULT_MOONSHINE_CACHE_CANDIDATES])
        if cache is None:
            stt_description = "stub (no Moonshine snapshot found)"
        else:
            # The report names the model, not the local cache path (the JSON may be committed).
            stt_engine, score_wer = build_local_moonshine_engine(cache), True
            stt_description = f"moonshine ({Settings().stt_model_id}, local snapshot)"
    config = SpeechScenarioMeasurementConfig(
        vad_input_gain_conditions_db=tuple(arguments.vad_gains_db),
        attribution_modes=tuple(arguments.attribution_modes),
        extraction_methods=tuple(arguments.extraction_methods),
    )
    sim_binary = resolve_sim_binary()
    scenes = []
    for scene_id in arguments.scenes:
        scene = render_and_load_room_scene(scene_id, arguments.cache_dir, sim_binary)
        scenes.append(await measure_speech_scene(scene, vad_model=vad_model, stt_engine=stt_engine, score_wer=score_wer, config=config))
    return {"schema_version": REPORT_SCHEMA_VERSION, "stt": stt_description, "wer_scored": score_wer, "scenes": scenes}


def main(argv: list[str] | None = None) -> int:
    # The scanner's onset pins trip MultiSensorBuffer's "buffer will grow" warning once per
    # utterance; it is expected here (short scenes) and drowns the table.
    logging.getLogger("minimappr.core.audio_buffer").setLevel(logging.ERROR)
    # node_only x steered method passes fail by design (no direction); the report lists them as n/a.
    logging.getLogger("minimappr.core.speech_utterance_pipeline").setLevel(logging.ERROR)
    arguments = parse_arguments(argv)
    started = time.perf_counter()
    report = asyncio.run(run(arguments))
    report["wall_seconds"] = round(time.perf_counter() - started, 1)
    print(f"STT: {report['stt']}; wall {report['wall_seconds']} s\n")
    print(format_speech_report_table(report))
    if arguments.out is not None:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {arguments.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
