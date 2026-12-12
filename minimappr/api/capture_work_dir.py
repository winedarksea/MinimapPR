"""Containment of client-supplied capture ``work_dir`` values.

``POST /api/v1/capture/start`` accepts a ``work_dir`` from the client and the
capture manager ``mkdir``s it and writes session files under it, so an
unchecked value is an arbitrary-directory write. Every work dir must resolve
(symlinks followed) to the capture root or a directory beneath it.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException

# Root every capture session writes under; relative to the server's working
# directory like the other ``data/*`` defaults in ``Settings``.
DEFAULT_CAPTURE_WORK_DIR = Path("data/captures")


def resolve_contained_capture_work_dir(
    requested_work_dir: str | None,
    capture_root_dir: Path = DEFAULT_CAPTURE_WORK_DIR,
) -> Path:
    """Return the resolved work dir for a capture, or raise HTTP 400.

    A relative ``requested_work_dir`` is taken relative to ``capture_root_dir``;
    an absolute one must already lie under it. ``Path.resolve`` follows any
    existing symlink, so a link inside the root that points outside is
    rejected too.
    """
    resolved_capture_root = capture_root_dir.resolve()
    if not requested_work_dir:
        return resolved_capture_root
    requested_path = Path(requested_work_dir)
    candidate_path = requested_path if requested_path.is_absolute() else resolved_capture_root / requested_path
    resolved_candidate = candidate_path.resolve()
    if not resolved_candidate.is_relative_to(resolved_capture_root):
        raise HTTPException(
            status_code=400,
            detail=f"work_dir must be inside the capture root {resolved_capture_root}",
        )
    return resolved_candidate
