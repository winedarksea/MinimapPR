"""Locate (or build) the Rust executables the replay benchmarks drive.

Ingest sidecar (``minimappr-ingest-sidecar``), resolved in this order:
1. ``MINIMAPPR_USE_CASE_GATE_SIDECAR_BINARY``: an already-built executable
   (e.g. a release build, or another checkout's binary on purpose);
2. ``cargo build`` (debug profile) of this checkout's workspace, asking Cargo
   for the produced path via ``--message-format=json`` instead of guessing
   ``target/`` (``CARGO_TARGET_DIR`` / ``.cargo/config.toml`` may move it).
A missing ``cargo`` raises ``RustBinaryUnavailable`` so callers can skip; a
failing build raises ``RuntimeError`` with the compiler output (a broken
sidecar must fail a gate, not skip it).

Simulator (``minimappr-sim``): ``MINIMAPPR_SIM_BINARY`` or
``target/release/minimappr-sim``, else ``cargo build --release -p minimappr-sim``
(the scenario tests already build it in release; rendering is CPU-bound).
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
from pathlib import Path

from minimappr.utils.platform_compatibility import executable_file_name

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SIDECAR_PACKAGE_NAME = "minimappr-ingest-sidecar"
SIDECAR_BINARY_NAME = "minimappr-ingest-sidecar"
SIDECAR_BINARY_ENVIRONMENT_VARIABLE = "MINIMAPPR_USE_CASE_GATE_SIDECAR_BINARY"
SIM_PACKAGE_NAME = "minimappr-sim"
SIM_BINARY_ENVIRONMENT_VARIABLE = "MINIMAPPR_SIM_BINARY"
DEFAULT_SIM_BINARY_PATH = REPOSITORY_ROOT / "target" / "release" / executable_file_name("minimappr-sim")
SIM_CARGO_BUILD_TIMEOUT_SECONDS = 1800


class RustBinaryUnavailable(RuntimeError):
    """The executable cannot be produced on this machine (no cargo, or a named binary is missing)."""


def cargo_is_available() -> bool:
    return shutil.which("cargo") is not None


@functools.lru_cache(maxsize=1)
def build_rust_sidecar_binary() -> Path:
    """Build the sidecar (debug profile) once per process and return its executable path."""
    return build_rust_sidecar_binary_in(REPOSITORY_ROOT)


@functools.lru_cache(maxsize=4)
def build_rust_sidecar_binary_in(repository_root: Path) -> Path:
    """Build the sidecar of the checkout at ``repository_root`` (the E10 gate measures other checkouts)."""
    completed = subprocess.run(
        [
            "cargo",
            "build",
            "--quiet",
            "--message-format=json",
            "--package",
            SIDECAR_PACKAGE_NAME,
            "--bin",
            SIDECAR_BINARY_NAME,
        ],
        cwd=str(repository_root),
        check=False,
        capture_output=True,
        text=True,
    )
    # stdout is captured for the JSON messages, so surface compiler errors here
    # instead of an opaque CalledProcessError.
    if completed.returncode != 0:
        raise RuntimeError(
            f"cargo build of {SIDECAR_BINARY_NAME!r} failed (exit {completed.returncode}); stderr:\n{completed.stderr}"
        )
    for line in completed.stdout.splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("reason") != "compiler-artifact":
            continue
        if message.get("target", {}).get("name") != SIDECAR_BINARY_NAME:
            continue
        executable = message.get("executable")
        if executable:
            return Path(executable)
    raise RuntimeError(f"cargo build reported no executable for {SIDECAR_BINARY_NAME!r}; stderr:\n{completed.stderr}")


def locate_or_build_sidecar_binary() -> Path:
    """The sidecar executable a benchmark should launch (see module docstring for the order)."""
    named = os.environ.get(SIDECAR_BINARY_ENVIRONMENT_VARIABLE)
    if named:
        named_path = Path(named)
        if not named_path.is_file():
            raise RustBinaryUnavailable(f"{SIDECAR_BINARY_ENVIRONMENT_VARIABLE}={named} is not a file")
        return named_path
    if not cargo_is_available():
        raise RustBinaryUnavailable("cargo is not on PATH; cannot build the Rust ingest sidecar")
    binary_path = build_rust_sidecar_binary()
    if not binary_path.is_file():
        raise RustBinaryUnavailable(f"cargo reported the sidecar at {binary_path}, which does not exist")
    return binary_path


def locate_or_build_sim_binary() -> Path:
    """The ``minimappr-sim`` executable that renders scenario bundles."""
    named = os.environ.get(SIM_BINARY_ENVIRONMENT_VARIABLE)
    if named:
        named_path = Path(named)
        if not named_path.is_file():
            raise RustBinaryUnavailable(f"{SIM_BINARY_ENVIRONMENT_VARIABLE}={named} is not a file")
        return named_path
    if DEFAULT_SIM_BINARY_PATH.is_file():
        return DEFAULT_SIM_BINARY_PATH
    cargo = shutil.which("cargo")
    if cargo is None:
        raise RustBinaryUnavailable("cargo is not on PATH; cannot build minimappr-sim")
    subprocess.run(
        [cargo, "build", "--release", "--quiet", "-p", SIM_PACKAGE_NAME],
        cwd=str(REPOSITORY_ROOT),
        check=True,
        timeout=SIM_CARGO_BUILD_TIMEOUT_SECONDS,
    )
    if not DEFAULT_SIM_BINARY_PATH.is_file():
        raise RustBinaryUnavailable(f"cargo built {SIM_PACKAGE_NAME} but {DEFAULT_SIM_BINARY_PATH} is missing")
    return DEFAULT_SIM_BINARY_PATH
