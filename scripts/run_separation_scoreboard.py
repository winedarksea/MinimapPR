#!/usr/bin/env python3
"""Regenerate the separation scoreboard (M5): render scenes, run separators, score, compare.

Renders every catalog scene (``minimappr-sim/scenarios/separation``) with ``minimappr-sim --stems``
(cached by scenario hash under ``data/sim_cache/separation_scenes``), runs every registered
separator (oracle baselines plus any external extractor that imports), prints a Markdown table
and compares gated scenes against the committed baseline.

    python scripts/run_separation_scoreboard.py [--scenes ID ...] [--separators NAME ...]
        [--json out.json] [--markdown out.md] [--write-baseline] [--cache-dir DIR]

Exit status 1 when the ratchet finds a regression or a missing row (unless --write-baseline).
Set MINIMAPPR_SIM_BINARY to use a prebuilt simulator.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from minimappr.sim.separation.oracle_reference_separators import registered_separator_names  # noqa: E402
from minimappr.sim.separation.separation_gate_config import (  # noqa: E402
    COMMITTED_SCOREBOARD_BASELINE_PATH,
    DEFAULT_RENDER_CACHE_DIRECTORY,
    DEFAULT_SEPARATION_GATE_CONFIG,
)
from minimappr.sim.separation.separation_scene_catalog import (  # noqa: E402
    SEPARATION_SCENE_CATALOG,
    SceneGating,
    select_scenes,
)
from minimappr.sim.separation.separation_scoreboard import (  # noqa: E402
    compare_scoreboard_to_baseline,
    format_scoreboard_table,
    load_scoreboard_json,
    run_separation_scoreboard,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", nargs="*", default=None, help="scene ids (default: every renderable scene)")
    parser.add_argument("--separators", nargs="*", default=None, help="separator names (default: all registered)")
    parser.add_argument("--json", type=Path, default=None, help="write the scoreboard JSON here")
    parser.add_argument("--markdown", type=Path, default=None, help="write the Markdown table here")
    parser.add_argument("--baseline", type=Path, default=COMMITTED_SCOREBOARD_BASELINE_PATH)
    parser.add_argument("--write-baseline", action="store_true", help="overwrite --baseline with this run")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_RENDER_CACHE_DIRECTORY)
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    config = DEFAULT_SEPARATION_GATE_CONFIG
    scenes = select_scenes(tuple(arguments.scenes) if arguments.scenes else None)
    separator_names = arguments.separators or registered_separator_names()
    scoreboard = run_separation_scoreboard(
        scenes, separator_names, config.evaluation, config.scene_pins, arguments.cache_dir
    )
    table = format_scoreboard_table(scoreboard)
    print(table)
    for scene in SEPARATION_SCENE_CATALOG:
        if scene.gating is SceneGating.PENDING:
            print(f"pending scene {scene.scene_id}: {scene.pending_reason}")
    for conditions in scoreboard.scene_conditions:
        for violation in conditions.violations(config.scene_pins):
            print(f"scene condition out of spec: {violation}")
    print(f"scoreboard took {scoreboard.elapsed_seconds:.1f} s")
    if arguments.json:
        scoreboard.write_json(arguments.json)
    if arguments.markdown:
        arguments.markdown.parent.mkdir(parents=True, exist_ok=True)
        arguments.markdown.write_text(table + "\n")
    if arguments.write_baseline:
        scoreboard.write_json(arguments.baseline)
        print(f"baseline written to {arguments.baseline}")
        return 0
    if not arguments.baseline.exists():
        print(f"no baseline at {arguments.baseline}; run with --write-baseline")
        return 1
    comparison = compare_scoreboard_to_baseline(scoreboard, load_scoreboard_json(arguments.baseline), config.ratchet)
    for finding in comparison.regressions:
        print(f"REGRESSION {finding.describe()}")
    for key in comparison.missing_rows:
        print(f"MISSING {'/'.join(key)}")
    for finding in comparison.improvements:
        print(f"improved {finding.describe()} (consider --write-baseline)")
    for key in comparison.rows_not_in_baseline:
        print(f"new row {'/'.join(key)} (not in baseline)")
    print("ratchet PASSED" if comparison.passed else "ratchet FAILED")
    return 0 if comparison.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
