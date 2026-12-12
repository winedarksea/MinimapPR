"""Client ``work_dir`` containment for capture start, and the recording-delete 404."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from minimappr.api.capture_work_dir import DEFAULT_CAPTURE_WORK_DIR, resolve_contained_capture_work_dir
from tests.recording_export_test_support import build_recording_test_app


@pytest.fixture()
def capture_root(tmp_path: Path, monkeypatch) -> Path:
    # Relative work dirs are cwd-relative (the historical meaning), like the default root itself.
    monkeypatch.chdir(tmp_path)
    root = tmp_path / DEFAULT_CAPTURE_WORK_DIR
    root.mkdir(parents=True)
    return root


def test_missing_work_dir_is_the_capture_root(capture_root: Path) -> None:
    assert resolve_contained_capture_work_dir(None) == capture_root.resolve()
    assert resolve_contained_capture_work_dir("") == capture_root.resolve()


def test_cwd_relative_and_absolute_work_dirs_inside_the_root_are_accepted(capture_root: Path) -> None:
    assert resolve_contained_capture_work_dir("data/captures/session-a") == (capture_root / "session-a").resolve()
    inside = capture_root / "absolute-inside"
    assert resolve_contained_capture_work_dir(str(inside)) == inside.resolve()


@pytest.mark.parametrize("escaping", ["data", "session-a", "data/captures/../elsewhere", "../outside", "/etc"])
def test_work_dirs_outside_the_root_are_rejected(capture_root: Path, escaping: str) -> None:
    with pytest.raises(HTTPException) as raised:
        resolve_contained_capture_work_dir(escaping)
    assert raised.value.status_code == 400


def test_symlink_inside_the_root_pointing_outside_is_rejected(capture_root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (capture_root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(HTTPException) as raised:
        resolve_contained_capture_work_dir("data/captures/link/session")
    assert raised.value.status_code == 400


def test_symlink_loop_is_a_bad_request(capture_root: Path) -> None:
    (capture_root / "loop-a").symlink_to(capture_root / "loop-b")
    (capture_root / "loop-b").symlink_to(capture_root / "loop-a")
    with pytest.raises(HTTPException) as raised:
        resolve_contained_capture_work_dir("data/captures/loop-a/session")
    assert raised.value.status_code == 400


def test_deleting_an_unknown_recording_is_404(tmp_path: Path) -> None:
    with TestClient(build_recording_test_app(tmp_path / "recordings.sqlite")) as client:
        response = client.delete("/api/v1/recordings/no-such-session")
    assert response.status_code == 404
    assert "no-such-session" in response.json()["detail"]
