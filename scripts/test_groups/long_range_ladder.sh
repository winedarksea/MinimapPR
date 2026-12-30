#!/usr/bin/env bash
# Long-range ladder gate on both ingest paths (about 15 minutes each).
# MINIMAPPR_LONG_RANGE_LADDER_QUICK=1 runs the iteration subset.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

start_group long_range_ladder
require_classifiers
# A missing sound kind is otherwise left out of the run without a word.
"$python_program" - <<'PYTHON' || fail "a sound kind is missing (set MINIMAPPR_DRONE_DATASET_DIR)"
import sys
from minimappr.sim.long_range_ladder_sources import available_coyote_recordings, coyote_recordings_directory
if not available_coyote_recordings():
    sys.exit(f"no coyote recordings under {coyote_recordings_directory()}")
PYTHON
require_program cargo
cargo build --release --quiet -p minimappr-sim
# A debug sidecar falls behind real time on three nodes.
cargo build --release --quiet -p minimappr-ingest-sidecar --bin minimappr-ingest-sidecar
target_directory="$(cargo metadata --format-version 1 --no-deps \
    | "$python_program" -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')"
export MINIMAPPR_USE_CASE_GATE_SIDECAR_BINARY="$target_directory/release/minimappr-ingest-sidecar"
export MINIMAPPR_RUN_USE_CASE_GATES=1
run_tests ladder -s tests/test_long_range_ladder_gate.py
# The same distances at published source levels, 100 m to 1 km. Scores are reported, not
# enforced; it fails only when a run is incomplete.
"$python_program" -m minimappr.sim.long_range_ladder_levels_run --backend both --classifier real || group_failed=1
finish_group
