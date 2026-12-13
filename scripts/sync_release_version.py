"""Set the release version in pyproject.toml and the root Cargo.toml.

CI runs this from the release tag so the PyPI package and the minimappr-core
crate publish at the same version. Fails if either version line is missing.

Usage: python scripts/sync_release_version.py <version>
"""

import re
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent

# Cargo only accepts SemVer, PyPI also PEP 440 (e.g. "0.3.0rc1"). Validate
# before writing either file so a bad tag fails with a clear message instead
# of a cargo manifest parse error after pyproject.toml was already rewritten.
SEMVER_RELEASE_VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$")

# The first top-level `version = "..."` in [project].
PYPROJECT_VERSION_PATTERN = re.compile(r'^version = ".*"$', flags=re.MULTILINE)
# `version = "..."` inside [workspace.package], before the next table header.
CARGO_WORKSPACE_VERSION_PATTERN = re.compile(
    r'(^\[workspace\.package\]\n(?:(?!^\[).*\n)*?)^version = ".*"$',
    flags=re.MULTILINE,
)


def rewrite_version_line(file_path: Path, pattern: re.Pattern, replacement: str) -> None:
    content = file_path.read_text()
    # Match first rather than compare output, so re-syncing an unchanged
    # version (tag equals the committed version) is not mistaken for a miss.
    if pattern.search(content) is None:
        raise SystemExit(f"version line not found in {file_path.name}")
    file_path.write_text(pattern.sub(replacement, content, count=1))


def main() -> None:
    if len(sys.argv) != 2 or not sys.argv[1]:
        raise SystemExit("usage: sync_release_version.py <version>")
    version = sys.argv[1]
    if SEMVER_RELEASE_VERSION_PATTERN.match(version) is None:
        raise SystemExit(f"release version {version!r} is not SemVer (X.Y.Z or X.Y.Z-pre)")
    rewrite_version_line(
        REPOSITORY_ROOT / "pyproject.toml",
        PYPROJECT_VERSION_PATTERN,
        f'version = "{version}"',
    )
    rewrite_version_line(
        REPOSITORY_ROOT / "Cargo.toml",
        CARGO_WORKSPACE_VERSION_PATTERN,
        rf'\g<1>version = "{version}"',
    )
    print(f"pyproject.toml and Cargo.toml version set to {version}")


if __name__ == "__main__":
    main()
