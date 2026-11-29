"""Build and locate the Rust ingest sidecar binary for oracle/e2e tests.

The logic lives in ``minimappr/sim/rust_build_artifacts.py`` so the use-case
benchmark bridge can share it; this module keeps the names tests import.
"""

from __future__ import annotations

from minimappr.sim.rust_build_artifacts import (
    REPOSITORY_ROOT,
    SIDECAR_BINARY_NAME,
    SIDECAR_PACKAGE_NAME,
    build_rust_sidecar_binary,
    build_rust_sidecar_binary_in,
    cargo_is_available,
)

__all__ = [
    "REPOSITORY_ROOT",
    "SIDECAR_BINARY_NAME",
    "SIDECAR_PACKAGE_NAME",
    "build_rust_sidecar_binary",
    "build_rust_sidecar_binary_in",
    "cargo_is_available",
]
