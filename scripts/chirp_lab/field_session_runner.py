"""One field session: server capture, N phones sweeping in their own slots, pull, file.

Rules this module keeps: nothing recorded is thrown away, every failure is printed and written to the
manifest, and no phone is left recording (each also carries its own stop time in case this process dies).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from chirp_lab_devices import LabConfig
from field_session_manifest import BUNDLE_NAME, SessionRecord
from field_session_phones import (
    PHONE_ERRORS,
    SessionPhone,
    check_running,
    phone_minus_laptop_clock_s,
    prepare_phone,
    pull_run,
    require_no_run,
    start_phone,
    stop_phone,
)
from field_session_schedule import MILLISECONDS_PER_SECOND, SessionTiming, SlotPlan, SweepParameters, phone_start_budget_s, plan_slots
from field_session_server import CaptureServer, ServerError

HEALTH_CHECK_INTERVAL_S = 5.0
CAPTURE_SOURCE = "voice_recognition"
# Scheduling lead on the phone's own output stream, not the session lead.
PLAYBACK_LEAD_MS = 300


@dataclass(frozen=True)
class SessionRequest:
    phones: tuple[SessionPhone, ...]
    sweep: SweepParameters
    timing: SessionTiming
    label: str
    output_root: Path
    media_volume: int | None = None


def _session_name(label: str) -> str:
    safe_label = re.sub(r"[^A-Za-z0-9_-]+", "-", label)
    return f"{dt.datetime.now():%Y%m%d_%H%M%S}_{safe_label}"


def _new_record(request: SessionRequest, server: CaptureServer, prepared: dict[str, dict]) -> SessionRecord:
    name = _session_name(request.label)
    directory = request.output_root / name
    directory.mkdir(parents=True)
    phones = [
        {
            "device": phone.name,
            "serial": phone.device.serial,
            "run_id": f"{name}_{phone.name}",
            "run_directory": phone.name,
            "channel": phone.device.chirp_channel,
            **prepared[phone.name],
            "taped_position_m": phone.taped_position_m,
            "position_std_m": phone.position_std_m,
            "self_path_m": phone.self_path_m,
            "self_path_std_m": phone.self_path_std_m,
            "speaker_offset_world_m": phone.speaker_offset_world_m,
            "slot_index": None,
            "slot_offset_ms": None,
            "started": False,
            "pulled": False,
            "emissions_played": None,
            "gnss_fix_count": None,
        }
        for phone in request.phones
    ]
    record = SessionRecord(directory, {
        "session_name": name,
        "label": request.label,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "starting",
        "server": {"url": server.base_url, "session_id": None, "capture_start_laptop_s": None, "capture_stop_laptop_s": None, "bundle": None},
        "sweep": asdict(request.sweep),
        "timing": asdict(request.timing),
        "schedule": None,
        "phones": phones,
        "problems": [],
    })
    record.save_or_raise()  # a folder that cannot be written is refused before anything records
    return record


def _prepare(config: LabConfig, request: SessionRequest, server: CaptureServer) -> dict[str, dict]:
    """Everything that can be refused before anything records is refused here, all at once."""
    failures = []
    prepared: dict[str, dict] = {}
    try:
        server.check_reachable()
    except ServerError as error:
        failures.append(f"server: {error}")
    for phone in request.phones:
        try:
            volume = prepare_phone(config, phone.device, request.media_volume)
            require_no_run(config, phone.device)
            prepared[phone.name] = {"media_volume": volume, "phone_minus_laptop_clock_s": phone_minus_laptop_clock_s(config, phone.device)}
        except PHONE_ERRORS as error:
            failures.append(f"{phone.name}: {error}")
    if failures:
        raise SystemExit("nothing was recorded:\n  " + "\n  ".join(failures))
    return prepared


def _launch_extras(entry: dict, sweep: SweepParameters, plan: SlotPlan, anchor_laptop_s: float, timing: SessionTiming) -> dict[str, object]:
    anchor_phone_s = anchor_laptop_s + entry["phone_minus_laptop_clock_s"]
    return {
        "mode": "chirp_lab",
        "run_id": entry["run_id"],
        "role": "A",
        "period_ms": plan.period_ms,
        "waveform": sweep.kind,
        "band_low_hz": float(sweep.band_low_hz),
        "band_high_hz": float(sweep.band_high_hz),
        "duration_s": float(sweep.duration_s),
        "level_dbfs": float(sweep.level_dbfs),
        "channel": entry["channel"],
        "source": CAPTURE_SOURCE,
        "lead_ms": PLAYBACK_LEAD_MS,
        "anchor_wall_ms": round(anchor_phone_s * MILLISECONDS_PER_SECOND),
        "slot_offset_ms": entry["slot_offset_ms"],
        "emission_count": plan.emissions_per_phone,
        "stop_at_wall_ms": round((anchor_phone_s + plan.end_after_anchor_s + timing.dead_man_grace_s) * MILLISECONDS_PER_SECOND),
    }


def _start_phones(config: LabConfig, request: SessionRequest, record: SessionRecord, plan: SlotPlan, anchor_laptop_s: float) -> list[SessionPhone]:
    running = []
    for phone, offset_ms in zip(request.phones, plan.slot_offsets_ms):
        entry = record.phone(phone.name)
        entry["slot_offset_ms"] = offset_ms
        entry["slot_index"] = plan.slot_offsets_ms.index(offset_ms)
        # Marked before the start: a half-started run still has files to pull.
        entry["started"] = True
        record.save()
        try:
            start_phone(config, phone.device, _launch_extras(entry, request.sweep, plan, anchor_laptop_s, request.timing))
        except PHONE_ERRORS as error:
            record.problem(phone.name, f"did not start: {error}")
            _stop_one(config, record, phone)
            continue
        running.append(phone)
        print(f"{phone.name}: recording, sweeps {offset_ms} ms into each {plan.period_ms} ms period")
    late_by_s = time.time() - anchor_laptop_s
    if late_by_s > 0:
        record.problem("schedule", f"the phones took {late_by_s:.1f} s longer to start than allowed: first sweeps are missing")
    return running


def _watch(config: LabConfig, record: SessionRecord, server: CaptureServer, running: list[SessionPhone], end_laptop_s: float) -> None:
    session_id = record.payload["server"]["session_id"]
    # A phone that missed one status call is asked again; the same trouble is reported once.
    last_problem: dict[str, str | None] = {phone.name: None for phone in running}
    server_recording = True
    while (remaining := end_laptop_s - time.time()) > 0:
        time.sleep(min(HEALTH_CHECK_INTERVAL_S, remaining))
        if time.time() >= end_laptop_s:
            return
        for phone in running:
            problem = None
            try:
                check_running(config, phone.device, record.phone(phone.name)["run_id"])
            except PHONE_ERRORS as error:
                problem = str(error)
            if problem is not None and problem != last_problem[phone.name]:
                record.problem(phone.name, problem)
            last_problem[phone.name] = problem
        if server_recording:
            try:
                state = server.capture_state(session_id)
                if state != "recording":
                    record.problem("server", f"the capture ended early (state {state}): is calibration_max_duration_s below the session length?")
                    server_recording = False
            except ServerError as error:
                record.problem("server", f"status check failed: {error}")
                server_recording = False


def _stop_one(config: LabConfig, record: SessionRecord, phone: SessionPhone) -> bool:
    """Whether the phone has closed its files."""
    try:
        stop_phone(config, phone.device, record.phone(phone.name)["run_id"])
    except PHONE_ERRORS as error:
        record.problem(phone.name, f"could not be stopped (it stops itself after the session): {error}")
        return False
    return True


def stop_server_capture(record: SessionRecord, server: CaptureServer) -> None:
    try:
        server.stop_capture(record.payload["server"]["session_id"])
        record.payload["server"]["capture_stop_laptop_s"] = time.time()
        record.save()
    except ServerError as error:
        record.problem("server", f"capture stop failed (the server stops it at its length): {error}")


def _count_events(path: Path) -> tuple[int, int]:
    played = fixes = 0
    for line in path.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:  # a killed app truncates its last line
            continue
        if event.get("type") == "emission" and event.get("played"):
            played += 1
        elif event.get("type") == "gnss_fix":
            fixes += 1
    return played, fixes


def pull_phone(config: LabConfig, record: SessionRecord, phone: SessionPhone, *, files_are_closed: bool) -> None:
    """``pulled`` means whole: anything less is kept too, but recover pulls it again."""
    entry = record.phone(phone.name)
    destination = record.directory / entry["run_directory"]
    try:
        pull_run(config, phone.device, entry["run_id"], destination)
        entry["pulled"] = files_are_closed
    except PHONE_ERRORS as error:
        record.problem(phone.name, f"{error} (the run stays on the phone; session-recover pulls it again)")
    events = destination / "events.jsonl"
    if events.is_file():
        entry["emissions_played"], entry["gnss_fix_count"] = _count_events(events)
        expected = (record.payload["schedule"] or {}).get("emissions_per_phone")
        if expected and entry["emissions_played"] < expected:
            record.problem(phone.name, f"played {entry['emissions_played']} of {expected} sweeps")
    record.save()


def fetch_bundle(record: SessionRecord, server: CaptureServer) -> None:
    try:
        server.download_bundle(record.payload["server"]["session_id"], record.directory / BUNDLE_NAME)
        record.payload["server"]["bundle"] = BUNDLE_NAME
        record.save()
    except (ServerError, OSError) as error:
        record.problem("server", f"no calibration bundle (session-recover fetches it later): {error}")


def finish(record: SessionRecord) -> int:
    record.write_alignment_session()
    record.payload["status"] = "complete_with_problems" if record.payload["problems"] else "complete"
    record.save()
    print(f"\nsession folder: {record.directory}")
    for entry in record.payload["phones"]:
        print(f"  {entry['device']}: pulled={entry['pulled']} sweeps={entry['emissions_played']} gnss_fixes={entry['gnss_fix_count']}")
    print(f"  server bundle: {record.payload['server']['bundle']}")
    for problem in record.payload["problems"]:
        print(f"  PROBLEM {problem['source']}: {problem['what']}")
    return 1 if record.payload["problems"] else 0


def run_field_session(config: LabConfig, server: CaptureServer, request: SessionRequest) -> int:
    timing = request.timing
    budget_s = phone_start_budget_s(len(request.phones), timing)
    # Refuses a session too short for these phones before anything is started.
    plan_slots(len(request.phones), request.sweep, timing, timing.capture_length_s - timing.server_stop_margin_s - budget_s)
    prepared = _prepare(config, request, server)
    record = _new_record(request, server, prepared)

    requested_laptop_s = time.time()
    try:
        session_id = server.start_calibration_capture(timing.capture_length_s)
    except ServerError as error:
        record.problem("server", f"capture start failed, no phone was started: {error}")
        return finish(record)
    record.payload["server"].update(session_id=session_id, capture_start_laptop_s=requested_laptop_s)
    record.payload["status"] = "recording"
    record.save()
    print(f"server capture {session_id} recording")

    launched: list[SessionPhone] = []
    try:
        anchor_laptop_s = time.time() + budget_s
        available_s = requested_laptop_s + timing.capture_length_s - timing.server_stop_margin_s - anchor_laptop_s
        plan = plan_slots(len(request.phones), request.sweep, timing, available_s)
        record.payload["schedule"] = {**plan.to_manifest(), "anchor_laptop_s": anchor_laptop_s}
        record.save()
        launched = list(request.phones)
        running = _start_phones(config, request, record, plan, anchor_laptop_s)
        if running:
            print(f"{plan.emissions_per_phone} sweeps per phone; stopping in {anchor_laptop_s + plan.end_after_anchor_s - time.time():.0f} s")
            _watch(config, record, server, running, anchor_laptop_s + plan.end_after_anchor_s)
        else:
            record.problem("schedule", "no phone is recording; ending the session")
    except KeyboardInterrupt:
        record.problem("operator", "interrupted: stopping and keeping what was recorded")
    except Exception as error:
        record.problem("runner", f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            # The capture first, so it ends right after the last sweep has arrived.
            stop_server_capture(record, server)
            stopped = {phone.name for phone in launched if _stop_one(config, record, phone)}
            for phone in launched:
                pull_phone(config, record, phone, files_are_closed=phone.name in stopped)
            fetch_bundle(record, server)
        except KeyboardInterrupt:
            record.problem("operator", "interrupted while collecting: session-recover fetches what is missing")
            raise
        finally:
            status = finish(record)
    return status


def recover_field_session(config: LabConfig, directory: Path) -> int:
    """Stop, pull and fetch whatever an interrupted or partly failed session still lacks."""
    record = SessionRecord.load(directory)
    server = CaptureServer(record.payload["server"]["url"])
    record.payload.setdefault("earlier_problems", []).extend(record.payload["problems"])
    record.payload["problems"] = []
    needs_bundle = record.payload["server"]["session_id"] and not record.payload["server"]["bundle"]
    if needs_bundle and record.payload["server"]["capture_stop_laptop_s"] is None:
        stop_server_capture(record, server)
    for entry in record.payload["phones"]:
        if entry["pulled"] or not entry["started"]:
            continue
        if entry["device"] not in config.devices:
            record.problem(entry["device"], "not in devices.json")
            continue
        phone = SessionPhone(config.devices[entry["device"]])
        pull_phone(config, record, phone, files_are_closed=_stop_one(config, record, phone))
    if needs_bundle:
        fetch_bundle(record, server)
    return finish(record)
