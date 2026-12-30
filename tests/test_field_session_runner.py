"""N-phone field session against a fake adb and a fake capture server: slots, filing, and failures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tests.field_session_fakes import FakeServer, install_fake_adb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "chirp_lab"))

import field_session_phones  # noqa: E402
import field_session_runner  # noqa: E402
import field_session_server  # noqa: E402
from chirp_lab_devices import Device, LabConfig  # noqa: E402
from field_session_cli import session_phones  # noqa: E402
from field_session_runner import SessionRequest, recover_field_session, run_field_session  # noqa: E402
from field_session_schedule import SessionTiming, SweepParameters, plan_slots  # noqa: E402

PHONE_NAMES = ("alpha", "bravo", "charlie")
# Seconds instead of minutes: the same arithmetic, small numbers.
FAST_TIMING = SessionTiming(
    capture_length_s=6.0, maximum_travel_distance_m=10.0, echo_tail_s=0.02, clock_uncertainty_guard_s=0.02,
    minimum_period_s=0.5, phone_start_allowance_s=0.6, sweep_lead_s=0.2, server_stop_margin_s=0.5,
)


@pytest.fixture()
def config() -> LabConfig:
    devices = {name: Device(name, f"SERIAL-{name}", name, "0.0.0.0", "right") for name in PHONE_NAMES}
    return LabConfig("com.example.app", "com.example.app.Launch", "com.example.app.Service", "com.example.app.Receiver", devices, {}, {})


@pytest.fixture()
def adb_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    state = tmp_path / "adb_state"
    state.mkdir()
    (state / "faults.json").write_text("{}")
    monkeypatch.setenv("FAKE_ADB_STATE", str(state))
    monkeypatch.setenv("ADB", str(install_fake_adb(tmp_path / "bin")))
    monkeypatch.setattr(field_session_runner, "HEALTH_CHECK_INTERVAL_S", 0.3)
    monkeypatch.setattr(field_session_phones, "RUNNING_TIMEOUT_S", 0.5)
    monkeypatch.setattr(field_session_phones, "STOPPED_TIMEOUT_S", 0.5)
    monkeypatch.setattr(field_session_phones, "STATUS_POLL_S", 0.05)
    monkeypatch.setattr(field_session_server, "BUNDLE_POLL_S", 0.05)
    return state


@pytest.fixture()
def server():
    fake = FakeServer()
    yield fake
    fake.close()


def inject(adb_state: Path, faults: dict) -> None:
    (adb_state / "faults.json").write_text(json.dumps({f"SERIAL-{name}": fault for name, fault in faults.items()}))


def phone_state(adb_state: Path, name: str) -> dict:
    return json.loads((adb_state / f"SERIAL-{name}.json").read_text())


def run(config: LabConfig, server: FakeServer, tmp_path: Path, **overrides) -> tuple[int, Path, dict]:
    phones = overrides.pop("phones", None) or tuple(
        field_session_phones.SessionPhone(config.devices[name]) for name in PHONE_NAMES
    )
    request = SessionRequest(phones, SweepParameters(duration_s=0.05), FAST_TIMING, "bench test", tmp_path / "sessions", **overrides)
    status = run_field_session(config, field_session_server.CaptureServer(server.url), request)
    (folder,) = (tmp_path / "sessions").iterdir()
    return status, folder, json.loads((folder / "session_manifest.json").read_text())


def test_slots_never_overlap_and_fit_the_capture() -> None:
    sweep, timing = SweepParameters(), SessionTiming()
    for count in (1, 2, 5, 9):
        plan = plan_slots(count, sweep, timing, available_s=100.0)
        starts = sorted(plan.slot_offsets_ms)
        gaps = [b - a for a, b in zip(starts, [*starts[1:], starts[0] + plan.period_ms])]
        heard_for_s = sweep.duration_s + 200.0 / 343.0 + timing.echo_tail_s + timing.clock_uncertainty_guard_s
        assert min(gaps) / 1000 >= heard_for_s - 0.001
        assert plan.end_after_anchor_s <= 100.0 < plan.end_after_anchor_s + plan.period_ms / 1000
    with pytest.raises(ValueError, match="cannot hold"):
        plan_slots(3, sweep, timing, available_s=1.0)


def test_a_clean_session_files_everything_in_one_folder(config, server, adb_state, tmp_path) -> None:
    inject(adb_state, {"bravo": {"clock_offset_s": 3600.0}})
    phones = (
        field_session_phones.SessionPhone(config.devices["alpha"], taped_position_m=(1.0, 2.0, 0.5), position_std_m=0.05),
        field_session_phones.SessionPhone(config.devices["bravo"]),
        field_session_phones.SessionPhone(config.devices["charlie"]),
    )
    status, folder, manifest = run(config, server, tmp_path, phones=phones)

    assert status == 0, manifest["problems"]
    assert manifest["server"]["session_id"] == "server-session-1"
    assert (folder / "calibration_bundle.zip").read_bytes() == b"PK-fake-bundle"
    assert server.posts() == ["/api/v1/capture/start", "/api/v1/capture/server-session-1/stop"]
    assert server.calls[1][2]["capture_kind"] == "calibration"
    assert server.calls[1][2]["max_duration_s"] == FAST_TIMING.capture_length_s
    assert manifest["sweep"]["band_low_hz"] == 400.0 and manifest["sweep"]["band_high_hz"] == 3200.0
    offsets = [phone["slot_offset_ms"] for phone in manifest["phones"]]
    assert len(set(offsets)) == 3
    anchor_ms = manifest["schedule"]["anchor_laptop_s"] * 1000
    anchors = {name: phone_state(adb_state, name)["extras"]["anchor_wall_ms"] for name in PHONE_NAMES}
    # Each phone gets the shared instant in its own clock.
    assert anchors["alpha"] == pytest.approx(anchor_ms, abs=200)
    assert anchors["bravo"] == pytest.approx(anchor_ms + 3_600_000, abs=200)
    for name in PHONE_NAMES:
        assert not phone_state(adb_state, name)["running"]
        assert {path.name for path in (folder / name).iterdir()} == {"capture.wav", "session.json", "events.jsonl"}
    alignment = json.loads((folder / "alignment_session.json").read_text())
    assert alignment["bundle"] == "calibration_bundle.zip"
    alpha, bravo, _charlie = alignment["phones"]
    clock_error_s = alpha.pop("phone_minus_true_clock_s")
    assert clock_error_s == pytest.approx(0.0, abs=0.2) and alpha.pop("clock_seed_std_s") == 0.5
    assert alpha == {
        "node_id": "alpha", "run_directory": "alpha", "taped_position_m": [1.0, 2.0, 0.5], "position_std_m": 0.05,
    }
    assert bravo["phone_minus_true_clock_s"] == pytest.approx(3600.0, abs=0.2)
    # The capture ends after the last sweep has arrived, and before the server would stop it itself.
    last_heard_s = manifest["schedule"]["anchor_laptop_s"] + manifest["schedule"]["end_after_anchor_s"]
    stopped_s = manifest["server"]["capture_stop_laptop_s"]
    assert last_heard_s <= stopped_s < manifest["server"]["capture_start_laptop_s"] + FAST_TIMING.capture_length_s
    assert all(phone["media_volume"] == 12 for phone in manifest["phones"])


def test_a_phone_that_will_not_start_is_loud_and_the_rest_record(config, server, adb_state, tmp_path, capsys) -> None:
    inject(adb_state, {"bravo": {"start_fails": True}})
    status, folder, manifest = run(config, server, tmp_path)

    assert status == 1
    assert "!!! bravo" in capsys.readouterr().out
    assert [problem["source"] for problem in manifest["problems"]][0] == "bravo"
    assert any("CHIRP_LAB_STOP" in call for call in phone_state(adb_state, "bravo")["calls"])
    assert (folder / "alpha" / "capture.wav").exists() and (folder / "charlie" / "capture.wav").exists()
    assert (folder / "calibration_bundle.zip").exists()
    assert not any(phone_state(adb_state, name)["running"] for name in ("alpha", "charlie"))


def test_a_phone_that_drops_out_is_reported_and_recovered_later(config, server, adb_state, tmp_path) -> None:
    inject(adb_state, {"charlie": {"vanish_after_start_s": 1.0}})
    status, folder, manifest = run(config, server, tmp_path)

    assert status == 1
    assert any(problem["source"] == "charlie" for problem in manifest["problems"])
    assert not manifest["phones"][2]["pulled"]
    assert (folder / "alpha" / "capture.wav").exists()
    assert [phone["node_id"] for phone in json.loads((folder / "alignment_session.json").read_text())["phones"]] == ["alpha", "bravo"]

    (adb_state / "reconnected").touch()
    assert recover_field_session(config, folder) == 0
    assert (folder / "charlie" / "capture.wav").exists()
    assert not phone_state(adb_state, "charlie")["running"]
    assert len(json.loads((folder / "alignment_session.json").read_text())["phones"]) == 3


def test_a_server_that_refuses_the_start_leaves_no_phone_started(config, server, adb_state, tmp_path) -> None:
    server.start_fails = True
    status, _folder, manifest = run(config, server, tmp_path)

    assert status == 1
    assert manifest["problems"][0]["source"] == "server"
    assert not any("am start" in call for name in PHONE_NAMES for call in phone_state(adb_state, name)["calls"])


def test_a_server_that_fails_at_the_end_keeps_the_phone_recordings(config, server, adb_state, tmp_path) -> None:
    server.stop_fails = True
    server.bundle_conflicts_before_ready = 10**6
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(field_session_server.CaptureServer.download_bundle, "__defaults__", (0.2,))
        status, folder, manifest = run(config, server, tmp_path)

    assert status == 1
    assert [problem["source"] for problem in manifest["problems"]] == ["server", "server"]
    assert not (folder / "calibration_bundle.zip").exists()
    for name in PHONE_NAMES:
        assert (folder / name / "capture.wav").exists()
        assert not phone_state(adb_state, name)["running"]

    server.stop_fails = False
    server.bundle_conflicts_before_ready = 0
    assert recover_field_session(config, folder) == 0
    assert (folder / "calibration_bundle.zip").exists()


def test_an_interrupt_stops_every_phone_and_keeps_the_data(config, server, adb_state, tmp_path, monkeypatch) -> None:
    def interrupted(*_arguments):
        raise KeyboardInterrupt

    monkeypatch.setattr(field_session_runner, "_watch", interrupted)
    status, folder, manifest = run(config, server, tmp_path)

    assert status == 1
    assert manifest["problems"][0]["source"] == "operator"
    for name in PHONE_NAMES:
        assert (folder / name / "capture.wav").exists()
        assert not phone_state(adb_state, name)["running"]


def test_nothing_records_when_a_phone_is_missing_at_the_outset(config, server, adb_state, tmp_path) -> None:
    inject(adb_state, {"bravo": {"absent": True}})
    with pytest.raises(SystemExit, match="bravo: not connected"):
        run(config, server, tmp_path)
    assert server.posts() == []


def test_taped_positions_need_an_accuracy(config) -> None:
    class Arguments:
        phone = ["alpha"]
        taped = ["alpha=1,2,3"]
        self_path: list[str] = []
        speaker_offset: list[str] = []

    with pytest.raises(SystemExit, match="X,Y,Z@STD_M"):
        session_phones(config, Arguments())


def test_millisecond_times_reach_the_app_as_long_extras(config, adb_state) -> None:
    field_session_phones.start_activity(config, config.devices["alpha"], {"run_id": "r", "anchor_wall_ms": 1_800_000_000_000, "period_ms": 4000})
    command = phone_state(adb_state, "alpha")["calls"][-1]
    assert "--el anchor_wall_ms 1800000000000" in command and "--ei period_ms 4000" in command


@pytest.mark.parametrize("broken_file", ["capture.wav", "events.jsonl"])
def test_a_broken_pull_is_not_aligned_and_is_pulled_again(config, server, adb_state, tmp_path, broken_file) -> None:
    inject(adb_state, {"bravo": {"pull_breaks_at": broken_file}})
    status, folder, manifest = run(config, server, tmp_path)

    assert status == 1
    assert not manifest["phones"][1]["pulled"]
    assert not (folder / "bravo" / broken_file).exists()  # half a file must not look like a whole one
    assert [phone["node_id"] for phone in json.loads((folder / "alignment_session.json").read_text())["phones"]] == ["alpha", "charlie"]

    inject(adb_state, {})
    assert recover_field_session(config, folder) == 0
    assert (folder / "bravo" / broken_file).stat().st_size > 2
    assert len(json.loads((folder / "alignment_session.json").read_text())["phones"]) == 3


def test_a_phone_that_ignores_the_stop_is_pulled_again_once_it_has_stopped(config, server, adb_state, tmp_path) -> None:
    inject(adb_state, {"bravo": {"ignores_stop": True}})
    status, folder, manifest = run(config, server, tmp_path)

    assert status == 1
    assert (folder / "bravo" / "capture.wav").exists()
    assert not manifest["phones"][1]["pulled"]
    # Its own stop time is the last resort: after the plan, and not long after.
    extras = phone_state(adb_state, "bravo")["extras"]
    planned_end_ms = extras["anchor_wall_ms"] + manifest["schedule"]["end_after_anchor_s"] * 1000
    assert extras["stop_at_wall_ms"] == pytest.approx(planned_end_ms + FAST_TIMING.dead_man_grace_s * 1000, abs=2)

    inject(adb_state, {})
    assert recover_field_session(config, folder) == 0
    assert json.loads((folder / "session_manifest.json").read_text())["phones"][1]["pulled"]


def test_missing_sweeps_are_reported(config, server, adb_state, tmp_path) -> None:
    inject(adb_state, {"bravo": {"played": 1}})
    status, _folder, manifest = run(config, server, tmp_path)
    assert status == 1
    assert [problem["source"] for problem in manifest["problems"]] == ["bravo"]
    assert "played 1 of" in manifest["problems"][0]["what"]


def test_a_muted_phone_is_refused_before_anything_records(config, server, adb_state, tmp_path) -> None:
    (adb_state / "SERIAL-bravo.json").write_text(json.dumps({"running": False, "volume": 0, "calls": []}))
    with pytest.raises(SystemExit, match="bravo: .*volume"):
        run(config, server, tmp_path)
    assert server.posts() == []


def test_a_session_never_writes_into_an_existing_folder(config, server, adb_state, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(field_session_runner, "_session_name", lambda _label: "same-name")
    run(config, server, tmp_path)
    with pytest.raises(FileExistsError):
        run(config, server, tmp_path)


def test_a_status_call_that_fails_does_not_count_as_a_stopped_run(config, server, adb_state, tmp_path) -> None:
    inject(adb_state, {"bravo": {"ignores_stop": True, "status_fails_after_stop": True}})
    status, _folder, manifest = run(config, server, tmp_path)
    assert status == 1
    assert not manifest["phones"][1]["pulled"]
    assert "not known to have stopped" in manifest["problems"][0]["what"]


def test_one_failed_status_call_does_not_end_a_phones_start(config, server, adb_state, tmp_path) -> None:
    inject(adb_state, {"bravo": {"first_run_status_fails": True}})
    status, _folder, manifest = run(config, server, tmp_path)
    assert status == 0, manifest["problems"]
    assert phone_state(adb_state, "bravo")["status_failed"]


def test_an_interrupt_while_collecting_still_files_the_session(config, server, adb_state, tmp_path, monkeypatch) -> None:
    def interrupted(*_arguments):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(field_session_runner, "fetch_bundle", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run(config, server, tmp_path)
    (folder,) = (tmp_path / "sessions").iterdir()
    manifest = json.loads((folder / "session_manifest.json").read_text())
    assert manifest["status"] == "complete_with_problems"
    assert all(phone["pulled"] for phone in manifest["phones"])
    assert recover_field_session(config, folder) == 0
    assert json.loads((folder / "alignment_session.json").read_text())["bundle"] == "calibration_bundle.zip"


def test_a_phone_that_stops_playing_is_reported_and_its_recording_kept(config, server, adb_state, tmp_path) -> None:
    inject(adb_state, {"bravo": {"playback_dies_after_s": 1.0}})
    status, folder, manifest = run(config, server, tmp_path)
    assert status == 1
    assert [problem["what"] for problem in manifest["problems"]] == ["still recording, but playback died"]
    assert manifest["phones"][1]["pulled"] and (folder / "bravo" / "capture.wav").exists()


def test_a_phone_is_still_watched_after_one_failed_status_call(config, server, adb_state, tmp_path) -> None:
    inject(adb_state, {"bravo": {"one_status_fails_while_recording": True, "playback_dies_after_s": 3.0}})
    _status, _folder, manifest = run(config, server, tmp_path)
    problems = [problem["what"] for problem in manifest["problems"]]
    assert len(problems) == 2 and "closed" in problems[0]
    assert problems[1] == "still recording, but playback died"


def test_recovering_a_session_leaves_a_later_one_running(config, server, adb_state, tmp_path) -> None:
    inject(adb_state, {"charlie": {"pull_breaks_at": "events.jsonl"}})
    _status, folder, _manifest = run(config, server, tmp_path)
    inject(adb_state, {})
    path = adb_state / "SERIAL-charlie.json"
    state = json.loads(path.read_text())
    state["running"], state["extras"]["run_id"] = True, "a_later_session"
    path.write_text(json.dumps(state))
    assert recover_field_session(config, folder) == 0
    assert (folder / "charlie" / "events.jsonl").exists()
    assert phone_state(adb_state, "charlie")["running"]


def test_a_full_laptop_disk_still_stops_and_pulls_the_phones(config, server, adb_state, tmp_path, monkeypatch, capsys) -> None:
    def disk_is_full(record) -> None:
        if any(phone["started"] for phone in record.payload["phones"]):
            raise OSError(28, "No space left on device")
        write_manifest(record)

    write_manifest = field_session_runner.SessionRecord.save_or_raise
    monkeypatch.setattr(field_session_runner.SessionRecord, "save_or_raise", disk_is_full)
    status, folder, _manifest = run(config, server, tmp_path)
    assert status == 1
    assert capsys.readouterr().out.count("!!! laptop: cannot write the session manifest") == 1
    for name in PHONE_NAMES:
        assert not phone_state(adb_state, name)["running"]
        assert (folder / name / "capture.wav").exists()


def test_a_phone_that_may_not_use_the_microphone_is_refused_at_the_outset(config, server, adb_state, tmp_path) -> None:
    inject(adb_state, {"bravo": {"no_microphone": True}})
    with pytest.raises(SystemExit, match="bravo: .* may not use the microphone"):
        run(config, server, tmp_path)
    assert server.posts() == []


def test_a_server_that_would_cut_the_session_short_starts_no_phone(config, server, adb_state, tmp_path) -> None:
    server.granted_length_s = FAST_TIMING.capture_length_s / 2
    status, _folder, manifest = run(config, server, tmp_path)
    assert status == 1
    assert "MINIMAPPR_CALIBRATION_MAX_DURATION_S" in manifest["problems"][0]["what"]
    assert [path.rsplit("/", 1)[1] for path in server.posts()] == ["start", "stop"]
    assert not any(phone["started"] for phone in manifest["phones"])
