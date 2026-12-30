# Shared by the test group scripts in this folder; source it, do not run it.
#
# Environment (all optional):
#   MINIMAPPR_TEST_PYTHON               Python to run the tests with (default: python)
#   MINIMAPPR_TEST_PROCESSES            parallel test processes (default: cores, at most 20)
#   MINIMAPPR_TEST_RESULTS_DIR          junit XML output (default: target/test_groups/<group>)
#   MINIMAPPR_USE_CASE_GATE_MODELS_DIR  classifier models (default: data/models)
#   MINIMAPPR_DRONE_DATASET_DIR         recordings for the ladder (default: drone_dataset/wav)
set -euo pipefail

test_groups_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(cd "$test_groups_directory/../.." && pwd)"
cd "$repository_root"

python_program="${MINIMAPPR_TEST_PYTHON:-python}"
export MINIMAPPR_USE_CASE_GATE_MODELS_DIR="${MINIMAPPR_USE_CASE_GATE_MODELS_DIR:-$repository_root/data/models}"
core_count="$(nproc)"
# The cap is for memory: a process that loads the classifiers needs about 1 GB.
test_processes="${MINIMAPPR_TEST_PROCESSES:-$((core_count < 20 ? core_count : 20))}"

# One thread per test process: every core is already busy with a process of its
# own, and idle BLAS threads spin (one test file cost 1,130 s of CPU against 19 s).
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

results_directory=""
group_failed=0

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

start_group() {
    group_name="$1"
    group_start_seconds=$SECONDS
    results_directory="${MINIMAPPR_TEST_RESULTS_DIR:-$repository_root/target/test_groups/$group_name}"
    mkdir -p "$results_directory"
    # An old report must not count for this run.
    rm -f "${results_directory:?}/parallel.xml" "${results_directory:?}/alone.xml" "${results_directory:?}/ladder.xml"
    command -v "$python_program" >/dev/null || fail "Python program '$python_program' not found (set MINIMAPPR_TEST_PYTHON)"
    "$python_program" -c 'import minimappr, pytest, pytest_asyncio, xdist' \
        || fail "test dependencies missing: $python_program -m pip install -e '.[dev]'"
}

# Without real models the classifier tests skip or fall back, and measure nothing.
require_classifiers() {
    "$python_program" - <<'PYTHON' || fail "a classifier is missing (see above)"
import sys
from minimappr.sim.use_case_classifier_mode import real_classifier_unavailable_reason
reason = real_classifier_unavailable_reason()
if reason:
    sys.exit(reason)
PYTHON
}

require_program() {
    command -v "$1" >/dev/null || fail "'$1' not found on PATH"
}

# Built once here so that parallel test processes do not queue on Cargo's lock.
build_rust_test_binaries() {
    require_program cargo
    cargo build --quiet -p minimappr-ingest-sidecar --bin minimappr-ingest-sidecar
    cargo build --release --quiet -p minimappr-sim
}

# The bindings go into the results folder, so the Python environment (which may
# serve other checkouts) is not changed and the tests never see a stale build.
build_python_bindings() {
    require_program cargo
    "$python_program" -m maturin --version >/dev/null || fail "maturin is missing: $python_program -m pip install maturin"
    local bindings_directory="$results_directory/python_bindings"
    rm -rf "${bindings_directory:?}"
    "$python_program" -m maturin build --quiet --release --interpreter "$python_program" \
        --manifest-path "$repository_root/minimappr-py/Cargo.toml" --out "$bindings_directory/wheel"
    "$python_program" -m pip install --quiet --no-deps --target "$bindings_directory/site" "$bindings_directory"/wheel/*.whl
    export PYTHONPATH="$bindings_directory/site${PYTHONPATH:+:$PYTHONPATH}"
}

# run_tests REPORT_NAME PYTEST_ARGUMENTS...
run_tests() {
    local report_name="$1"
    shift
    local status=0
    "$python_program" -m pytest -q --junitxml="$results_directory/$report_name.xml" "$@" || status=$?
    # 5 = nothing selected: fine only for the tests that run alone, a group may have none.
    if [[ $status -ne 0 && ! ( $status -eq 5 && $report_name == alone ) ]]; then
        group_failed=1
    fi
}

# Tests with a real-time limit fail on a busy machine, so they run alone afterwards.
run_tests_in_parallel_then_alone() {
    local marker_expression="$1"
    shift
    local prefix="${marker_expression:+($marker_expression) and }"
    run_tests parallel -n "$test_processes" --dist worksteal -m "${prefix}not load_sensitive" "$@"
    run_tests alone -m "${prefix}load_sensitive" "$@"
}

finish_group() {
    "$python_program" "$test_groups_directory/check_test_reports.py" \
        --allowed-skips "$test_groups_directory/allowed_skips.txt" "$results_directory"/*.xml || group_failed=1
    echo "$group_name: $((SECONDS - group_start_seconds)) s, results in $results_directory"
    if [[ $group_failed -ne 0 ]]; then
        fail "$group_name failed"
    fi
    echo "$group_name passed"
}
