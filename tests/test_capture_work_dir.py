"""Client ``work_dir`` containment for capture start, and the recording-delete 404."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from minimappr.api.capture_work_dir import resolve_contained_capture_work_dir
from tests.recording_export_test_support import build_recording_test_app


def test_missing_work_dir_is_the_capture_root(tmp_path: Path) -> None:
    assert resolve_contained_capture_work_dir(None, tmp_path) == tmp_path.resolve()
    assert resolve_contained_capture_work_dir("", tmp_path) == tmp_path.resolve()


def test_relative_and_absolute_work_dirs_inside_the_root_are_accepted(tmp_path: Path) -> None:
    assert resolve_contained_capture_work_dir("session-a/take-1", tmp_path) == (tmp_path / "session-a" / "take-1").resolve()
    inside = tmp_path / "absolute-inside"
    assert resolve_contained_capture_work_dir(str(inside), tmp_path) == inside.resolve()


@pytest.mark.parametrize("escaping", ["..", "../elsewhere", "a/../../elsewhere", "/etc"])
def test_work_dirs_escaping_the_root_are_rejected(tmp_path: Path, escaping: str) -> None:
    root = tmp_path / "captures"
    root.mkdir()
    with pytest.raises(HTTPException) as raised:
        resolve_contained_capture_work_dir(escaping, root)
    assert raised.value.status_code == 400


def test_symlink_inside_the_root_pointing_outside_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "captures"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(HTTPException) as raised:
        resolve_contained_capture_work_dir("link/session", root)
    assert raised.value.status_code == 400


def test_deleting_an_unknown_recording_is_404(tmp_path: Path) -> None:
    with TestClient(build_recording_test_app(tmp_path / "recordings.sqlite")) as client:
        response = client.delete("/api/v1/recordings/no-such-session")
    assert response.status_code == 404
    assert "no-such-session" in response.json()["detail"]
