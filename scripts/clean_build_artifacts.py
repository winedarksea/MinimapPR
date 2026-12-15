#!/usr/bin/env python3
"""Prune accumulated Rust / Gradle build artifacts. Dry-run unless ``--apply``.

Why this exists: Cargo never garbage-collects ``target/`` (target-dir GC is
still nightly-only). Every feature, flag, or toolchain change writes new
hash-suffixed artifacts beside the old ones, and per-triple dirs for targets
you stopped building (Android debug, x86_64 emulator, iOS) just sit there.
In Nov 2026 that had reached 7 copies of each crate and ~6 GB of dead triples.

Everything removed here is regenerable; the only cost is a slower next build.
Data, models, and recordings are never touched. The drone-head embedding
cache prunes its own superseded generations (``EmbeddingCache``).

Usage:
    python scripts/clean_build_artifacts.py            # report only
    python scripts/clean_build_artifacts.py --apply    # delete
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

CARGO_TARGET_DIRECTORIES = (
    REPO_ROOT / "target",
    REPO_ROOT / "minimappr-frontend" / "target",
    REPO_ROOT / "field-relay-worker" / "target",
)
GRADLE_BUILD_DIRECTORY_GLOBS = ("field-app/*/build", "field-app/build")
CARGO_PROFILE_DIRECTORY_NAMES = ("debug", "release")

# A profile dir (e.g. target/aarch64-linux-android/debug) untouched this long
# belongs to a build you no longer run.
DEFAULT_STALE_AFTER_DAYS = 14
# A live profile dir above this size is mostly superseded duplicate artifacts;
# wiping it costs one full rebuild. Healthy dirs here sit around 0.3–1.5 GB.
DEFAULT_PROFILE_SIZE_CAP_GIGABYTES = 3.0
# Incremental session data regenerates on the next build of that crate.
DEFAULT_INCREMENTAL_STALE_AFTER_DAYS = 3

BYTES_PER_GIGABYTE = 1024**3
SECONDS_PER_DAY = 86_400


@dataclass(frozen=True, slots=True)
class PruneCandidate:
    path: Path
    size_bytes: int
    reason: str


def directory_size_and_newest_mtime(directory: Path) -> tuple[int, float]:
    total_bytes = 0
    newest_mtime = directory.stat().st_mtime
    for root, _dirs, files in os.walk(directory):
        for name in files:
            try:
                stat = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            total_bytes += stat.st_size
            newest_mtime = max(newest_mtime, stat.st_mtime)
    return total_bytes, newest_mtime


def cargo_profile_directories(target_directory: Path) -> list[Path]:
    """Host profiles (target/debug) plus cross-target ones (target/<triple>/debug)."""
    found = []
    for child in target_directory.iterdir():
        if not child.is_dir():
            continue
        if child.name in CARGO_PROFILE_DIRECTORY_NAMES:
            found.append(child)
        else:
            found.extend(p for p in child.iterdir() if p.is_dir() and p.name in CARGO_PROFILE_DIRECTORY_NAMES)
    return found


def collect_cargo_candidates(
    target_directory: Path,
    now: float,
    stale_after_days: float,
    profile_size_cap_bytes: int,
    incremental_stale_after_days: float,
) -> list[PruneCandidate]:
    candidates: list[PruneCandidate] = []
    for profile_directory in cargo_profile_directories(target_directory):
        size_bytes, newest_mtime = directory_size_and_newest_mtime(profile_directory)
        idle_days = (now - newest_mtime) / SECONDS_PER_DAY
        if idle_days > stale_after_days:
            candidates.append(PruneCandidate(profile_directory, size_bytes, f"unused for {idle_days:.0f} days"))
            continue
        if size_bytes > profile_size_cap_bytes:
            candidates.append(
                PruneCandidate(profile_directory, size_bytes, "over size cap (accumulated duplicate artifacts)")
            )
            continue
        incremental_directory = profile_directory / "incremental"
        if incremental_directory.is_dir():
            for crate_session in incremental_directory.iterdir():
                crate_size, crate_mtime = directory_size_and_newest_mtime(crate_session)
                crate_idle_days = (now - crate_mtime) / SECONDS_PER_DAY
                if crate_idle_days > incremental_stale_after_days:
                    candidates.append(
                        PruneCandidate(crate_session, crate_size, f"incremental data idle {crate_idle_days:.0f} days")
                    )
    return candidates


def collect_gradle_candidates(now: float, stale_after_days: float) -> list[PruneCandidate]:
    candidates = []
    for pattern in GRADLE_BUILD_DIRECTORY_GLOBS:
        for build_directory in REPO_ROOT.glob(pattern):
            size_bytes, newest_mtime = directory_size_and_newest_mtime(build_directory)
            idle_days = (now - newest_mtime) / SECONDS_PER_DAY
            if idle_days > stale_after_days:
                candidates.append(PruneCandidate(build_directory, size_bytes, f"unused for {idle_days:.0f} days"))
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="delete (default: report only)")
    parser.add_argument("--stale-after-days", type=float, default=DEFAULT_STALE_AFTER_DAYS)
    parser.add_argument("--profile-size-cap-gb", type=float, default=DEFAULT_PROFILE_SIZE_CAP_GIGABYTES)
    parser.add_argument("--incremental-stale-after-days", type=float, default=DEFAULT_INCREMENTAL_STALE_AFTER_DAYS)
    args = parser.parse_args()

    now = time.time()
    candidates: list[PruneCandidate] = []
    for target_directory in CARGO_TARGET_DIRECTORIES:
        if target_directory.is_dir():
            candidates += collect_cargo_candidates(
                target_directory,
                now,
                args.stale_after_days,
                int(args.profile_size_cap_gb * BYTES_PER_GIGABYTE),
                args.incremental_stale_after_days,
            )
    candidates += collect_gradle_candidates(now, args.stale_after_days)

    if not candidates:
        print("Nothing to prune.")
        return 0
    for candidate in sorted(candidates, key=lambda c: -c.size_bytes):
        relative_path = candidate.path.relative_to(REPO_ROOT)
        print(f"{candidate.size_bytes / BYTES_PER_GIGABYTE:7.2f} GB  {relative_path}  ({candidate.reason})")
    total_gigabytes = sum(c.size_bytes for c in candidates) / BYTES_PER_GIGABYTE
    if not args.apply:
        print(f"\n{total_gigabytes:.2f} GB reclaimable. Re-run with --apply to delete.")
        return 0
    for candidate in candidates:
        shutil.rmtree(candidate.path, ignore_errors=True)
    print(f"\nFreed {total_gigabytes:.2f} GB.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
