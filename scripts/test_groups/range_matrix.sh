#!/usr/bin/env bash
# The 64-cell range matrix, 1 m to 1 km, through the real sidecar and app.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

start_group range_matrix
require_classifiers
build_rust_test_binaries
run_tests parallel -n "$test_processes" --dist worksteal tests/test_localization_range_matrix_realistic.py
finish_group
