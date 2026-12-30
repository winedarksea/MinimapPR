"""Simulated phone + tetra sessions with known truth, written to disk as the real files.

Independent of the solver on purpose: sound is evaluated in continuous time from
the sweep's own frequency law at each receiver's true sample instants. No FFT,
template, resampler, clock model or bundle writer of the alignment tool is used.
"""

from __future__ import annotations

import io
import json
import math
import wave
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tests.tetra_geometry_fixtures import TETRA_SENSOR_OFFSETS_M

START_NS = 1_790_000_000_000_000_000
SITE_ORIGIN = {"lat": 45.0, "lon": -93.0, "alt_m": 250.0}
BAND_HZ = (400.0, 3200.0)
SWEEP_SECONDS = 0.05
PHONE_RATE = 48_000
TETRA_RATE = 32_000
FRAME_SAMPLES = 640
METRES_PER_DEGREE_LAT = 111_131.8


@dataclass
class SimulatedPhone:
    node_id: str
    position_m: tuple[float, float, float]  # as the operator states it
    slot_s: float
    first_period: int = 1
    period_count: int = 25
    clock_error_s: float = 0.4
    drift_ppm: float = 50.0
    unplayed: tuple[int, ...] = ()
    muted_periods: tuple[int, ...] = ()  # played but heard by nobody else (covered speaker)
    capture_drop: tuple[float, float] | None = None  # (at phone second, lost seconds)
    position_source: str = "tape"  # tape | gnss | none
    position_error_m: tuple[float, float, float] | None = None  # None: drawn from position_std_m


@dataclass
class SimulatedTetra:
    node_id: str
    position_m: tuple[float, float, float]
    yaw_deg: float = 0.0
    time_quality: str = "gps_locked"
    drift_ppm: float = 8.0
    reboot_at_s: float | None = None
    second_boot_clock_error_s: float = 0.0
    second_boot_predicted_error_ns: int | None = None  # given: that boot reports GPS holdover
    receipt_timed_span_s: tuple[float, float] | None = None  # packet times unusable, receipt 30 ms late
    dead_channels: tuple[int, ...] = ()  # microphones that record only zeros


@dataclass
class SimulationSetup:
    phones: list[SimulatedPhone]
    tetras: list[SimulatedTetra]
    seconds: float = 120.0
    period_s: float = 4.0
    sweep_seconds: float = SWEEP_SECONDS
    phone_position_std_m: float = 0.05
    tetra_position_std_m: float = 0.05
    gnss_accuracy_m: float = 4.0
    own_path_m: float = 0.15
    own_path_std_m: float = 0.01
    temperature_c: float = 20.0
    temperature_error_std_c: float = 2.0
    wind_std_mps: float = 1.5
    noise_rms: float = 2e-3
    source_level: float = 0.5  # amplitude at 1 m
    ground_reflection: float = 0.6
    wall_x_m: float | None = 25.0  # a building face, reflection louder than the ground's
    wall_reflection: float = 0.5
    blocked_paths: dict = field(default_factory=dict)  # (phone, receiver) -> extra metres, direct sound gone
    environment_source: str = "live"
    frame_timing_schema: int = 2


@dataclass
class SimulatedTruth:
    """``phone_time_s(id, sample)``: true seconds after START_NS of a capture sample."""

    phone_clocks: dict
    phone_positions_m: dict
    tetra_positions_m: dict
    play_times_s: dict
    speakers_m: dict

    def speaker_distance_m(self, phone_id: str, receiver_id: str) -> float:
        """Direct path from a phone's speaker to a receiver (a tetra's centre)."""
        receiver = {**self.phone_positions_m, **self.tetra_positions_m}[receiver_id]
        return float(np.linalg.norm(receiver - self.speakers_m[phone_id]))

    def phone_time_s(self, node_id: str, sample: float) -> float:
        return self.phone_clocks[node_id](sample)


def sweep_value(t: np.ndarray, sweep_seconds: float = SWEEP_SECONDS) -> np.ndarray:
    """Up then down hyperbolic sweep at continuous time (period grows linearly with time)."""
    half = sweep_seconds / 2.0
    low, high = BAND_HZ
    value = np.zeros_like(t)
    for start, f0, f1 in ((0.0, low, high), (half, high, low)):
        u = t - start
        inside = (u >= 0.0) & (u < half)
        u = u[inside]
        period_slope = (1.0 / f1 - 1.0 / f0) / half
        cycles = np.log1p(period_slope * u * f0) / period_slope
        ramp = 0.05 * half
        edge = np.minimum(u, half - 1.0 / PHONE_RATE - u)
        gain = np.where(edge < ramp, 0.5 - 0.5 * np.cos(np.pi * np.maximum(edge, 0.0) / ramp), 1.0)
        value[inside] = np.sin(2.0 * np.pi * cycles) * gain
    return value


class _PhoneClock:
    """True time of capture sample n, with one optional hole in the capture."""

    def __init__(self, start_s: float, drift_ppm: float, drop: tuple[float, float] | None) -> None:
        self.start_s, self.rate, self.drop = start_s, 1.0 + drift_ppm * 1e-6, drop

    def __call__(self, sample):
        nominal = np.asarray(sample, dtype=np.float64) / PHONE_RATE
        time = self.start_s + nominal * self.rate
        if self.drop is not None:
            time = time + np.where(nominal >= self.drop[0], self.drop[1], 0.0)
        return time

    def sample_at(self, time_s: float) -> float:
        nominal = (time_s - self.start_s) / self.rate
        if self.drop is not None and nominal >= self.drop[0]:
            nominal = max(nominal - self.drop[1] / self.rate, self.drop[0])
        return nominal * PHONE_RATE


def _add_sweep(
    audio: np.ndarray, time_of_sample, first_guess: float, arrival_s: float, amplitude: float, rate: int, sweep_seconds: float
):
    first = max(int(first_guess) - 200, 0)
    last = min(first + int(sweep_seconds * rate) + 400, audio.shape[0])
    if last <= first:
        return
    index = np.arange(first, last)
    audio[first:last] += amplitude * sweep_value(time_of_sample(index) - arrival_s, sweep_seconds)


def _outdoor_noise(random: np.random.Generator, count: int, rms: float) -> np.ndarray:
    white = random.normal(0.0, rms, count)
    # Wind: strong below the sweep band.
    rumble = np.zeros(count)
    state = 0.0
    kicks = random.normal(0.0, rms * 0.6, count // 64 + 2)
    coarse = np.empty_like(kicks)
    for i, kick in enumerate(kicks):
        state = 0.9 * state + kick
        coarse[i] = state
    rumble = np.interp(np.arange(count) / 64.0, np.arange(kicks.shape[0]), coarse)
    return white + rumble


def _pcm(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()


def _wav_bytes(channels: np.ndarray, rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(channels.shape[0])
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(_pcm(channels.T))
    return buffer.getvalue()


def _geo(position_m) -> dict:
    east_scale = 111_412.84 * math.cos(math.radians(45.0)) - 93.5 * math.cos(math.radians(135.0))
    return {
        "lat": SITE_ORIGIN["lat"] + position_m[1] / METRES_PER_DEGREE_LAT,
        "lon": SITE_ORIGIN["lon"] + position_m[0] / east_scale,
        "alt_m": SITE_ORIGIN["alt_m"] + position_m[2],
    }


def simulate_session(folder: Path, setup: SimulationSetup, seed: int) -> tuple[Path, SimulatedTruth]:
    """Writes tetras.zip, one run folder per phone and session.json; returns (session.json, truth)."""
    random = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    true_temperature = setup.temperature_c + random.normal(0.0, setup.temperature_error_std_c)
    speed = 331.3 + 0.606 * true_temperature + 0.0124 * 50.0
    wind = random.normal(0.0, setup.wind_std_mps, 2)

    def flight_s(source: np.ndarray, receiver: np.ndarray) -> float:
        path = receiver - source
        distance = float(np.sqrt(np.sum(path**2)))
        return distance / (speed + float(wind @ path[:2]) / distance)

    tetra_positions = {
        t.node_id: np.asarray(t.position_m) + random.normal(0.0, setup.tetra_position_std_m, 3) for t in setup.tetras
    }
    phone_positions, speakers, clocks, own_paths = {}, {}, {}, {}
    for phone in setup.phones:
        error = phone.position_error_m
        if error is None:
            error = random.normal(0.0, setup.phone_position_std_m, 3)
        phone_positions[phone.node_id] = np.asarray(phone.position_m) + np.asarray(error)
        own_paths[phone.node_id] = setup.own_path_m + random.normal(0.0, setup.own_path_std_m)
        direction = random.normal(size=3)
        speakers[phone.node_id] = phone_positions[phone.node_id] + own_paths[phone.node_id] * direction / np.linalg.norm(direction)
        # Capture starts shortly before the phone's first possible slot, and not on any grid.
        start_s = random.uniform(0.5, 1.5)
        clocks[phone.node_id] = _PhoneClock(start_s, phone.drift_ppm, phone.capture_drop)

    phone_samples = {
        p.node_id: int((setup.seconds - 3.0 - (p.capture_drop[1] if p.capture_drop else 0.0)) * PHONE_RATE) for p in setup.phones
    }
    phone_audio = {p.node_id: _outdoor_noise(random, phone_samples[p.node_id], setup.noise_rms) for p in setup.phones}
    tetra_samples = int(setup.seconds * TETRA_RATE)
    tetra_audio = {
        t.node_id: np.stack([_outdoor_noise(random, tetra_samples, setup.noise_rms) for _ in range(4)]) for t in setup.tetras
    }
    tetra_start = {t.node_id: random.uniform(0.0, 0.01) for t in setup.tetras}

    play_times: dict = {}
    events: dict = {p.node_id: [] for p in setup.phones}
    for phone in setup.phones:
        clock = clocks[phone.node_id]
        latency_s = random.uniform(0.02, 0.2)
        nano_offset = int(random.integers(10**12, 10**14))
        capture_start_true = float(clock(0.0))

        def monotonic_ns(true_s: float) -> int:
            # System.nanoTime runs on another crystal than the audio codec.
            return nano_offset + int((true_s - capture_start_true) * 1e9 * (1.0 + 3e-6))

        for period in range(phone.first_period, phone.first_period + phone.period_count):
            output_frame = int(round((period * setup.period_s + phone.slot_s) * PHONE_RATE))
            play_s = capture_start_true + latency_s + output_frame / PHONE_RATE * clock.rate
            index = period
            played = period not in phone.unplayed
            events[phone.node_id].append(
                {
                    "t_ns": monotonic_ns(play_s - 0.1),
                    "type": "emission",
                    "emission_index": index,
                    "output_frame_index": output_frame,
                    "target_ns": monotonic_ns(play_s - 0.01 + random.normal(0.0, 0.003)),
                    "played": played,
                    "channel": "right",
                }
            )
            if not played or play_s > setup.seconds - 4.0:
                continue
            play_times[(phone.node_id, index)] = play_s
            own_arrival = play_s + own_paths[phone.node_id] / speed
            _add_sweep(phone_audio[phone.node_id], clock, clock.sample_at(own_arrival), own_arrival, 0.7, PHONE_RATE, setup.sweep_seconds)
            if period in phone.muted_periods:
                continue
            speaker = speakers[phone.node_id]

            def paths_to(receiver: np.ndarray, receiver_id: str):
                distance = float(np.linalg.norm(receiver - speaker))
                blocked = setup.blocked_paths.get((phone.node_id, receiver_id))
                if blocked is not None:
                    yield play_s + flight_s(speaker, receiver) + blocked / speed, 0.5 * setup.source_level / distance
                    return
                yield play_s + flight_s(speaker, receiver), setup.source_level / distance
                image = speaker * np.asarray([1.0, 1.0, -1.0])
                yield play_s + flight_s(image, receiver), setup.ground_reflection * setup.source_level / float(np.linalg.norm(receiver - image))
                if setup.wall_x_m is not None:
                    image = np.asarray([2.0 * setup.wall_x_m - speaker[0], speaker[1], speaker[2]])
                    yield play_s + flight_s(image, receiver), setup.wall_reflection * setup.source_level / float(np.linalg.norm(receiver - image))

            for other in setup.phones:
                if other.node_id != phone.node_id:
                    other_clock = clocks[other.node_id]
                    for arrival, amplitude in paths_to(phone_positions[other.node_id], other.node_id):
                        _add_sweep(phone_audio[other.node_id], other_clock, other_clock.sample_at(arrival), arrival, amplitude, PHONE_RATE, setup.sweep_seconds)
            for tetra in setup.tetras:
                rate = TETRA_RATE * (1.0 - tetra.drift_ppm * 1e-6)
                start = tetra_start[tetra.node_id]
                yaw = math.radians(tetra.yaw_deg)
                turn = np.asarray([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
                for channel, offset in enumerate(TETRA_SENSOR_OFFSETS_M):
                    mic = tetra_positions[tetra.node_id] + turn @ np.asarray(offset)
                    for arrival, amplitude in paths_to(mic, tetra.node_id):
                        _add_sweep(tetra_audio[tetra.node_id][channel], lambda n: start + n / rate, (arrival - start) * rate, arrival, amplitude, TETRA_RATE, setup.sweep_seconds)

        for second in range(1, int(phone_samples[phone.node_id] / PHONE_RATE)):
            frame = second * PHONE_RATE + int(random.integers(0, 500))
            true_s = float(clock(frame))
            stamp_ns = monotonic_ns(true_s)
            events[phone.node_id].append(
                {
                    "t_ns": stamp_ns,
                    "type": "capture_timestamp",
                    "frame_position": frame,
                    "nano_time": stamp_ns + int(random.normal(0.0, 1e6)),
                    "wall_ms": int((START_NS + (true_s + phone.clock_error_s) * 1e9) / 1e6),
                }
            )
        if phone.position_source == "gnss":
            fix_error = random.normal(0.0, setup.gnss_accuracy_m / 1.51, 2)
            fix = phone_positions[phone.node_id] + np.asarray([*fix_error, 0.0])
            geo = _geo(fix)
            for second in range(0, 100, 5):
                events[phone.node_id].append(
                    {  # every key the app writes (GnssRunEvents.kt); it writes null for what it does not know
                        "t_ns": second, "type": "gnss_fix", "latitude_deg": geo["lat"], "longitude_deg": geo["lon"],
                        "altitude_m": geo["alt_m"], "horizontal_accuracy_m": setup.gnss_accuracy_m, "vertical_accuracy_m": None,
                        "utc_ms": START_NS // 1_000_000 + second * 1000, "elapsed_realtime_ns": second, "elapsed_realtime_now_ns": second,
                        "provider": "gps", "satellites_used": None, "satellites_in_view": None,
                    }
                )

    _write_phone_folders(folder, setup, phone_audio, events)
    _write_bundle(folder / "tetras.zip", setup, tetra_audio, tetra_start, random)
    session = {"bundle": "tetras.zip", "phones": []}
    for phone in setup.phones:
        entry = {
            "node_id": phone.node_id,
            "run_directory": phone.node_id,
            "self_path_m": setup.own_path_m,
            "self_path_std_m": setup.own_path_std_m,
        }
        if phone.position_source == "tape":
            entry |= {"taped_position_m": list(phone.position_m), "position_std_m": setup.phone_position_std_m}
        session["phones"].append(entry)
    session_path = folder / "session.json"
    session_path.write_text(json.dumps(session))
    return session_path, SimulatedTruth(clocks, phone_positions, tetra_positions, play_times, speakers)


def _write_phone_folders(folder: Path, setup: SimulationSetup, audio: dict, events: dict) -> None:
    for phone in setup.phones:
        directory = folder / phone.node_id
        directory.mkdir(exist_ok=True)
        (directory / "capture.wav").write_bytes(_wav_bytes(audio[phone.node_id][None, :], PHONE_RATE))
        waveform = {"kind": "updown_hfm", "band_low_hz": BAND_HZ[0], "band_high_hz": BAND_HZ[1], "duration_s": setup.sweep_seconds}
        (directory / "session.json").write_text(json.dumps({"run_id": "sim", "schedule": {"waveform": waveform}}))
        lines = sorted(events[phone.node_id], key=lambda event: event["t_ns"])
        (directory / "events.jsonl").write_text("\n".join(json.dumps(event) for event in lines) + "\n")


def _frame_entry(
    tetra: SimulatedTetra, setup: SimulationSetup, sequence: int, offset: int, count: int, true_s: float, random: np.random.Generator
) -> dict:
    is_second_boot = tetra.reboot_at_s is not None and true_s >= tetra.reboot_at_s
    span = tetra.receipt_timed_span_s
    is_receipt = span is not None and span[0] <= true_s < span[1]
    error_s = (tetra.second_boot_clock_error_s if is_second_boot else 0.0) + (0.030 if is_receipt else 0.0)
    entry = {
        "sample_offset": offset,
        "sample_count": min(FRAME_SAMPLES, count - offset),
        "start_time_ns": START_NS + round((true_s + error_s) * 1e9 + random.normal(0.0, 500.0)),
        "time_quality": tetra.time_quality,
        "sequence": sequence,
    }
    if setup.frame_timing_schema == 1:
        return entry
    predicted_ns = tetra.second_boot_predicted_error_ns if is_second_boot else None
    if predicted_ns is not None:
        entry["time_quality"] = "gps_holdover"
    return entry | {
        "boot_session": "boot-8" if is_second_boot else "boot-7",
        "holdover_active": predicted_ns is not None,
        "holdover_age_ms": None if predicted_ns is None else 1000,
        "predicted_clock_error_ns": predicted_ns,
        "start_time_is_packet_time": not is_receipt,
        "boot_id": 22 if is_second_boot else 11,
    }


def _write_bundle(path: Path, setup: SimulationSetup, audio: dict, starts: dict, random: np.random.Generator) -> None:
    nodes = []
    with zipfile.ZipFile(path, "w") as bundle:
        for tetra in setup.tetras:
            rate = TETRA_RATE * (1.0 - tetra.drift_ppm * 1e-6)
            start = starts[tetra.node_id]
            count = audio[tetra.node_id].shape[1]
            frames = [
                _frame_entry(tetra, setup, sequence, offset, count, start + offset / rate, random)
                for sequence, offset in enumerate(range(0, count, FRAME_SAMPLES))
            ]
            audio[tetra.node_id][list(tetra.dead_channels)] = 0.0
            bundle.writestr(f"audio/{tetra.node_id}.wav", _wav_bytes(audio[tetra.node_id], TETRA_RATE))
            bundle.writestr(
                f"frame_timing/{tetra.node_id}.json",
                json.dumps({"schema_version": setup.frame_timing_schema, "node_id": tetra.node_id, "sample_rate_hz": TETRA_RATE, "frames": frames}),
            )
            nodes.append(
                {
                    "node_id": tetra.node_id,
                    "node_type": "sirith_tetra",
                    "audio_file": f"audio/{tetra.node_id}.wav",
                    "frame_timing_file": f"frame_timing/{tetra.node_id}.json",
                    "sample_rate_hz": TETRA_RATE,
                    "audio_start_time_ns": START_NS + round(start * 1e9),
                    "channel_sensor_ids": [f"{tetra.node_id}:ch{i}" for i in range(4)],
                    "position_m": list(tetra.position_m),
                    "position_source": "operator_override",
                    "position_std_m": setup.tetra_position_std_m,
                    "sensor_offsets_m": [list(offset) for offset in TETRA_SENSOR_OFFSETS_M],
                    "orientation": {"yaw_deg": tetra.yaw_deg, "pitch_deg": 0.0, "roll_deg": 0.0},
                }
            )
        manifest = {
            "schema_version": 1,
            "kind": "minimappr_calibration_bundle",
            "session_id": "simulated",
            "time_window": {"start_ns": START_NS, "end_ns": START_NS + int(setup.seconds * 1e9)},
            "site": {"origin": SITE_ORIGIN, "coordinate_mode": "flat"},
            "environment": {
                "temperature_c": setup.temperature_c,
                "humidity_fraction": 0.5,
                "source": setup.environment_source,
            },
            "nodes": nodes,
        }
        bundle.writestr("manifest.json", json.dumps(manifest))
        bundle.writestr("ground_truth.json", json.dumps({"schema_version": 2, "events": []}))


def acceptance_setup(seed: int) -> SimulationSetup:
    """The plan's acceptance case: offsets, 50 ppm, noise, reflections, a missed sweep, a late phone."""
    random = np.random.default_rng(10_000 + seed)
    errors = random.normal(0.0, 0.7, 3)
    signs = random.choice([-1.0, 1.0], 3)
    return SimulationSetup(
        phones=[
            SimulatedPhone("phone-a", (6.0, 9.0, 1.2), 0.0, clock_error_s=errors[0], drift_ppm=50.0 * signs[0], muted_periods=(9,)),
            SimulatedPhone("phone-b", (-8.0, 5.0, 1.0), 1.3, clock_error_s=errors[1], drift_ppm=50.0 * signs[1], unplayed=(14,)),
            SimulatedPhone("phone-c", (3.0, -12.0, 1.4), 2.7, first_period=8, period_count=18, clock_error_s=errors[2], drift_ppm=-50.0 * signs[2]),
        ],
        tetras=[SimulatedTetra("tetra-1", (0.0, 0.0, 1.5), 104.0), SimulatedTetra("tetra-2", (14.0, 3.0, 1.6), -30.0, drift_ppm=-5.0)],
    )
