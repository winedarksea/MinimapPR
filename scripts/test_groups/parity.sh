#!/usr/bin/env bash
# Python and Rust must agree: the tests marked `parity`, then the Rust tests
# that read the same fixtures.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

start_group parity
require_classifiers
build_rust_test_binaries
build_python_bindings
run_tests_in_parallel_then_alone parity tests
cargo test -p minimappr-core -p minimappr-ingest-sidecar || group_failed=1
finish_group
