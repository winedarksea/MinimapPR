"""The phone scripts find adb through ``ADB``, then PATH, and say so when neither works."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS / "chirp_lab"))
sys.path.insert(0, str(SCRIPTS / "live_test"))

from chirp_lab_devices import load_lab_config  # noqa: E402
from tetra_phone_playback import connected_serials  # noqa: E402


def _fake_program(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    program = directory / name
    program.write_text("#!/bin/sh\n")
    program.chmod(0o755)
    return program


def test_the_adb_variable_wins_over_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    named = _fake_program(tmp_path / "sdk", "my-adb")
    _fake_program(tmp_path / "bin", "adb")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("ADB", str(named))

    assert load_lab_config().adb == str(named)


def test_without_the_variable_adb_comes_from_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    program = _fake_program(tmp_path / "bin", "adb")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.delenv("ADB", raising=False)
    commands: list[list[str]] = []

    def runner(command, **_kwargs):
        commands.append(command)
        return type("Completed", (), {"stdout": "List of devices attached\n"})()

    assert load_lab_config().adb == str(program)
    connected_serials(runner)
    assert commands == [[str(program), "devices"]]


@pytest.mark.parametrize("configured", [None, "/nowhere/adb"])
def test_a_missing_adb_is_a_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    if configured is None:
        monkeypatch.delenv("ADB", raising=False)
    else:
        monkeypatch.setenv("ADB", configured)

    with pytest.raises(FileNotFoundError, match="ADB"):
        load_lab_config().adb
    with pytest.raises(FileNotFoundError, match="ADB"):
        connected_serials()
