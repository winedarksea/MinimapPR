#!/usr/bin/env bash
# The whole Python suite, in parallel: run after every change.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

start_group quick_python
require_program ffmpeg
require_classifiers
build_rust_test_binaries
build_python_bindings
run_tests_in_parallel_then_alone "" tests
finish_group
