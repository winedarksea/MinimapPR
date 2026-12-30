"""A broken file costs the session, phone or node it belongs to, and is named; the rest goes on."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest

from minimappr.calibration.phone_alignment.phone_run_folder import PhoneRunFolderError, load_phone_run_folder
from minimappr.calibration.phone_alignment.session_description import SessionDescriptionError, load_session_file
from minimappr.calibration.phone_alignment.tetra_receivers import TetraBundleError, load_tetra_bundle
from scripts import align_phone_session
from scripts.align_phone_session import main as align_phone_session_main
from tests.phone_alignment_session_simulator import SimulatedPhone, SimulatedTetra, SimulationSetup, simulate_session


@pytest.fixture(scope="module")
def good_session(tmp_path_factory) -> Path:
    """Two phones and two tetras, 40 s."""
    folder = tmp_path_factory.mktemp("good") / "good"
    phones = [
        SimulatedPhone("phone-a", (6.0, 9.0, 1.2), 0.0, period_count=6),
        SimulatedPhone("phone-b", (-8.0, 5.0, 1.0), 1.3, period_count=6),
    ]
    tetras = [SimulatedTetra("tetra-1", (0.0, 0.0, 1.5), 104.0), SimulatedTetra("tetra-2", (14.0, 3.0, 1.6), -30.0)]
    simulate_session(folder, SimulationSetup(phones, tetras, seconds=40.0), 1)
    return folder


def _copy(good_session: Path, tmp_path: Path, name: str) -> Path:
    return Path(shutil.copytree(good_session, tmp_path / name))


def _rewrite_zip(path: Path, change) -> None:
    """``change(name, content)`` gives the new content, or None to leave the member out."""
    with zipfile.ZipFile(path) as source:
        members = [(name, change(name, source.read(name))) for name in source.namelist()]
    with zipfile.ZipFile(path, "w") as out:
        for name, content in members:
            if content is not None:
                out.writestr(name, content)


def _break_session(folder: Path, kind: str) -> None:
    session_path, bundle_path = folder / "session.json", folder / "tetras.zip"
    session = json.loads(session_path.read_text())
    if kind == "bundle is no zip":
        bundle_path.write_bytes(b"PK-fake-bundle")
    elif kind == "zip without manifest":
        _rewrite_zip(bundle_path, lambda name, content: None if name == "manifest.json" else content)
    elif kind == "session is no JSON":
        session_path.write_text("{not json")
    elif kind == "session is a list":
        session_path.write_text("[]")
    elif kind == "phone's own session.json":
        shutil.copy(folder / "phone-a" / "session.json", session_path)
    else:
        del session["phones"][0][kind]
        session_path.write_text(json.dumps(session))


@pytest.mark.parametrize(
    ("kind", "said"),
    [
        ("bundle is no zip", "not a readable zip"),
        ("zip without manifest", "manifest.json"),
        ("session is no JSON", "not valid JSON"),
        ("session is a list", "list of phones"),
        ("phone's own session.json", "list of phones"),
        ("node_id", "node_id"),
        ("run_directory", "run_directory"),
    ],
)
def test_an_unreadable_session_is_named_by_the_modules_own_error(good_session, tmp_path, kind, said) -> None:
    folder = _copy(good_session, tmp_path, "broken")
    _break_session(folder, kind)
    with pytest.raises((SessionDescriptionError, TetraBundleError), match=said):
        load_tetra_bundle(load_session_file(folder / "session.json")[0])


def test_a_batch_goes_on_after_broken_sessions(good_session, tmp_path, capsys) -> None:
    kinds = ("bundle is no zip", "zip without manifest", "node_id", "run_directory")
    broken = [_copy(good_session, tmp_path, f"broken-{index}") for index in range(len(kinds))]
    for folder, kind in zip(broken, kinds):
        _break_session(folder, kind)
    sessions = [str(folder / "session.json") for folder in [*broken, good_session]]
    assert align_phone_session_main([*sessions, "--output-dir", str(tmp_path / "out")]) == 1
    assert capsys.readouterr().out.count("FAILED") == len(kinds)
    assert (tmp_path / "out" / "good_merged.zip").is_file()


@pytest.mark.parametrize("content", ["{not json", "[]", "{}", '{"schedule": null}', '{"schedule": {"waveform": {"kind": "whistle"}}}'])
def test_a_phone_with_a_broken_session_file_is_left_out_and_the_others_align(good_session, tmp_path, content, capsys) -> None:
    folder = _copy(good_session, tmp_path, "half")
    (folder / "phone-b" / "session.json").write_text(content)
    with pytest.raises(PhoneRunFolderError, match="session.json"):
        load_phone_run_folder(folder / "phone-b")
    if content != "{not json":
        return  # one full run is enough
    assert align_phone_session_main([str(folder / "session.json"), "--output-dir", str(tmp_path / "out")]) == 1
    report = json.loads((tmp_path / "out" / "half_alignment.json").read_text())
    assert set(report["phones"]) == {"phone-a"}
    assert "not valid JSON" in report["unaligned_phones"]["phone-b"]
    assert "phone-b: NOT ALIGNED" in capsys.readouterr().out


def test_an_event_without_its_keys_is_that_phones_problem(good_session, tmp_path) -> None:
    folder = _copy(good_session, tmp_path, "events") / "phone-b"
    with (folder / "events.jsonl").open("a") as events:
        events.write('{"t_ns": 1, "type": "emission", "target_ns": 5, "played": true}\n')
    with pytest.raises(PhoneRunFolderError, match="emission_index"):
        load_phone_run_folder(folder)


def test_a_node_with_broken_audio_is_left_out_and_the_others_carry_the_session(good_session, tmp_path) -> None:
    folder = _copy(good_session, tmp_path, "node")
    _rewrite_zip(folder / "tetras.zip", lambda name, content: b"no wav" if name == "audio/tetra-2.wav" else content)
    align_phone_session_main([str(folder / "session.json"), "--output-dir", str(tmp_path / "out")])
    report = json.loads((tmp_path / "out" / "node_alignment.json").read_text())
    assert set(report["phones"]) == {"phone-a", "phone-b"}
    assert "cannot be read" in report["unused_nodes"]["tetra-2"]
    assert any(warning.startswith("tetra-2: not used") for warning in report["warnings"])


def test_a_failed_rerun_leaves_no_earlier_result_behind(good_session, tmp_path) -> None:
    folder = _copy(good_session, tmp_path, "again")
    command = [str(folder / "session.json"), "--output-dir", str(tmp_path / "out")]
    assert align_phone_session_main(command) == 0
    _break_session(folder, "zip without manifest")
    assert align_phone_session_main(command) == 1
    assert list((tmp_path / "out").iterdir()) == []


def test_an_unexpected_error_in_one_session_does_not_stop_the_next(good_session, tmp_path, monkeypatch, capsys) -> None:
    broken = _copy(good_session, tmp_path, "broken")
    load = align_phone_session.load_session_file

    def load_or_fail(path):
        if path.parent == broken:
            raise KeyError("surprise")
        return load(path)

    monkeypatch.setattr(align_phone_session, "load_session_file", load_or_fail)
    sessions = [str(folder / "session.json") for folder in (broken, good_session)]
    assert align_phone_session_main([*sessions, "--output-dir", str(tmp_path / "out")]) == 1
    assert "surprise" in capsys.readouterr().out
    assert (tmp_path / "out" / "good_merged.zip").is_file()


def test_a_tetra_without_a_recorded_yaw_is_not_taken_to_face_north(good_session, tmp_path, capsys) -> None:
    folder = _copy(good_session, tmp_path, "no-yaw")

    def without_yaw(name: str, content: bytes) -> bytes:
        if name != "manifest.json":
            return content
        manifest = json.loads(content)
        for node in manifest["nodes"]:
            node["orientation"]["yaw_deg"] = None
        return json.dumps(manifest).encode()

    _rewrite_zip(folder / "tetras.zip", without_yaw)
    align_phone_session_main([str(folder / "session.json"), "--output-dir", str(tmp_path / "out")])
    sources = json.loads((tmp_path / "out" / "no-yaw_alignment.json").read_text())["tetra_accuracy"]["sources"]
    assert len(sources) == 2
    for source in sources:
        assert source["tetras_only"] is None
        assert source["nodes_without_recorded_yaw"] == ["tetra-1", "tetra-2"]
    assert "no recorded yaw: tetra-1, tetra-2" in capsys.readouterr().out
