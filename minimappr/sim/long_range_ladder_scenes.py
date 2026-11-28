"""Scenes of the long-range ladder gate, rendered by ``minimappr-sim``.

``render_calibrated_ladder_bundle``: three tetra nodes in a triangle around
the site origin; each SNR step's clip is played once per distance
(``fixture_audio_scenarios.build_distance_ladder_scenario``: golden-angle
bearings, one call after another, then a noise-only tail). The target is an
in-band SNR at the nearest node, so the bundle is rendered twice: pass 1 at a
loud fixed level measures each call's attenuation (spreading, absorption,
ground) against the rendered ambient floor; pass 2 rescales each call to its
target (propagation is linear and the seed fixes the noise, so pass 2 lands
on target; its measured SNR is recorded anyway).

``render_rain_noise_bundle``: the same nodes with no source, plus the faint
admission sweep's rain model added to every microphone (no rain in the
simulator; reusing the sweep's model keeps "77/h in rain" comparable).
"""

from __future__ import annotations

import io
import math
import wave
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from minimappr.calibration.bundle import CalibrationBundle, load_bundle
from minimappr.core.localization import speed_of_sound_mps
from minimappr.sim.fixture_audio_scenarios import (
    NODE_HEIGHT_M,
    SIM_ENVIRONMENT,
    build_distance_ladder_scenario,
    scenario_to_toml,
)
from minimappr.sim.long_range_ladder_config import SOURCE_KINDS_BY_NAME, LadderSceneConfig
from minimappr.sim.long_range_ladder_sources import LadderSourceClip
from minimappr.sim.synthetic_noise_backgrounds import Background, in_band_rms, render_background
from minimappr.sim.use_case_replay_bridge import render_scenario_bundle

NANOSECONDS_PER_SECOND = 1_000_000_000
DECIBELS_PER_POWER_DECADE = 10.0
PCM16_WRITE_SCALE = 32767.0
RAIN_SCENE_KIND_NAME = "rain_noise"
# Vertices of the node triangle, degrees counter-clockwise from east.
TRIANGLE_VERTEX_ANGLES_DEG = (90.0, 210.0, 330.0)
NODE_ID_PREFIX = "tetra-"


@dataclass(frozen=True)
class LadderEmission:
    """One call of the ladder, on the bundle clock (seconds from the bundle start)."""

    event_id: str
    kind_name: str
    individual_id: str
    distance_m: float
    target_snr_db: float
    measured_snr_db: float
    source_level_db_spl_at_1m: float
    position_m: tuple[float, float, float]
    emission_start_seconds: float
    duration_seconds: float
    arrival_start_seconds_by_node: dict[str, float]
    nearest_node_id: str
    source_recording: str | None = None

    @property
    def first_arrival_seconds(self) -> float:
        return min(self.arrival_start_seconds_by_node.values())

    @property
    def last_arrival_end_seconds(self) -> float:
        return max(self.arrival_start_seconds_by_node.values()) + self.duration_seconds


@dataclass(frozen=True)
class LadderBundle:
    kind_name: str
    bundle_path: Path
    node_positions_m: dict[str, tuple[float, float, float]]
    bundle_start_ns: int
    capture_seconds: float
    emissions: tuple[LadderEmission, ...] = field(default_factory=tuple)

    def noise_tail_start_seconds(self, exclusion_seconds: float) -> float:
        """Start of the noise-only tail: every arrival over, plus ``exclusion_seconds``."""
        if not self.emissions:
            return 0.0
        return max(emission.last_arrival_end_seconds for emission in self.emissions) + exclusion_seconds

    @property
    def array_centroid_m(self) -> np.ndarray:
        return np.mean(np.asarray(list(self.node_positions_m.values()), dtype=np.float64), axis=0)


def triangle_node_devices(scene: LadderSceneConfig) -> list[dict]:
    circumradius_m = scene.node_triangle_side_m / math.sqrt(3.0)
    devices = []
    for index, angle_deg in enumerate(TRIANGLE_VERTEX_ANGLES_DEG):
        angle_rad = math.radians(angle_deg)
        devices.append(
            {
                "device_id": f"{NODE_ID_PREFIX}{chr(ord('a') + index)}",
                "kind": scene.node_device_kind,
                "position_m": [
                    round(circumradius_m * math.cos(angle_rad), 3),
                    round(circumradius_m * math.sin(angle_rad), 3),
                    NODE_HEIGHT_M,
                ],
            }
        )
    return devices


def silence_between_calls_seconds(scene: LadderSceneConfig) -> float:
    """The ladder restarts at the nearest distance for every clip, so a call
    must wait out the farthest previous call's extra propagation delay."""
    speed_mps = speed_of_sound_mps(SIM_ENVIRONMENT["temperature_c"], SIM_ENVIRONMENT["humidity_fraction"])
    farthest_m = max(scene.distances_m) + scene.node_triangle_side_m
    return farthest_m / speed_mps + scene.silence_margin_seconds


def ladder_scenario(
    kind_name: str, clips: list[LadderSourceClip], scene: LadderSceneConfig
) -> tuple[dict, dict[str, tuple[LadderSourceClip, float]]]:
    """The scenario dict and, per individual id, its (clip, distance)."""
    kind = SOURCE_KINDS_BY_NAME[kind_name]
    scenario = build_distance_ladder_scenario(
        [clip.clip for clip in clips],
        seed=scene.seed,
        distances_m=scene.distances_m,
        silence_between_calls_s=silence_between_calls_seconds(scene),
        noise_tail_seconds=scene.noise_tail_seconds,
    )
    scenario["name"] = f"long_range_ladder_{kind_name}_s{scene.seed}"
    scenario["devices"] = triangle_node_devices(scene)
    cells: dict[str, tuple[LadderSourceClip, float]] = {}
    for clip in clips:
        for distance_m in scene.distances_m:
            cells[f"{clip.clip.short_code}-{int(distance_m)}m"] = (clip, distance_m)
    for source in scenario["sources"]:
        source["species"] = kind_name
        source["label"] = kind_name
        source["label_category"] = kind.label_category
        for call in source["calls"]:
            call["level_db_spl_at_1m"] = scene.calibration_source_level_db_spl_at_1m
    missing = {source["individual_id"] for source in scenario["sources"]} - set(cells)
    if missing:
        raise ValueError(f"ladder sources without a cell: {sorted(missing)}")
    return scenario, cells


def render_scenario_dict(scenario: dict, out_path: Path, *, seed: int) -> CalibrationBundle:
    scenario_path = out_path.with_suffix(".toml")
    scenario_path.parent.mkdir(parents=True, exist_ok=True)
    scenario_path.write_text(scenario_to_toml(scenario), encoding="utf-8")
    return load_bundle(render_scenario_bundle(scenario_path, out_path, seed=seed))


def bundle_node_positions_m(bundle: CalibrationBundle) -> dict[str, tuple[float, float, float]]:
    return {node["node_id"]: tuple(float(value) for value in node["position_m"]) for node in bundle.manifest["nodes"]}


def bundle_capture_seconds(bundle: CalibrationBundle) -> float:
    window = bundle.manifest["time_window"]
    return (int(window["end_ns"]) - int(window["start_ns"])) / NANOSECONDS_PER_SECOND


def _segment(audio: np.ndarray, sample_rate_hz: int, start_seconds: float, end_seconds: float) -> np.ndarray:
    start = max(0, int(round(start_seconds * sample_rate_hz)))
    end = min(audio.shape[1], int(round(end_seconds * sample_rate_hz)))
    if end <= start:
        raise ValueError(f"empty audio segment {start_seconds:.3f}-{end_seconds:.3f} s")
    return audio[:, start:end].astype(np.float64)


def measured_in_band_snr_db(
    bundle: CalibrationBundle,
    node_id: str,
    signal_span_seconds: tuple[float, float],
    noise_span_seconds: tuple[float, float],
    band_hz: tuple[float, float],
) -> float:
    """In-band SNR of a call at one node: (call power - floor power) / floor
    power, both as the mean over the node's microphones (the admission sweep's
    convention). -inf when the call is not above the floor."""
    audio, sample_rate_hz = bundle.node_audio(node_id)
    noise_rms = in_band_rms(_segment(audio, sample_rate_hz, *noise_span_seconds), band_hz, sample_rate_hz=sample_rate_hz)
    total_rms = in_band_rms(_segment(audio, sample_rate_hz, *signal_span_seconds), band_hz, sample_rate_hz=sample_rate_hz)
    signal_power = total_rms**2 - noise_rms**2
    if signal_power <= 0.0:
        return -math.inf
    return DECIBELS_PER_POWER_DECADE * math.log10(signal_power / noise_rms**2)


def _emission_rows(
    bundle: CalibrationBundle,
    kind_name: str,
    cells: dict[str, tuple[LadderSourceClip, float]],
    noise_tail_exclusion_seconds: float,
) -> list[LadderEmission]:
    """Geometry of every non-echo call, with its SNR measured on this render."""
    kind = SOURCE_KINDS_BY_NAME[kind_name]
    nodes = bundle_node_positions_m(bundle)
    start_ns = int(bundle.manifest["time_window"]["start_ns"])
    speed_mps = float(bundle.manifest["environment"]["speed_of_sound_mps"])
    centroid_m = np.mean(np.asarray(list(nodes.values())), axis=0)
    partial: list[dict] = []
    for event in bundle.events:
        if event.get("is_echo_source"):
            continue
        clip, distance_m = cells[event["individual_id"]]
        position_m = np.asarray(event["position_m"], dtype=np.float64)
        emission_start_seconds = (int(event["start_ns"]) - start_ns) / NANOSECONDS_PER_SECOND
        arrivals = {
            node_id: emission_start_seconds + float(np.linalg.norm(position_m - np.asarray(node_m))) / speed_mps
            for node_id, node_m in nodes.items()
        }
        partial.append(
            {
                "event": event,
                "clip": clip,
                "distance_m": distance_m,
                "position_m": position_m,
                "emission_start_seconds": emission_start_seconds,
                "duration_seconds": (int(event["end_ns"]) - int(event["start_ns"])) / NANOSECONDS_PER_SECOND,
                "arrivals": arrivals,
                "nearest_node_id": min(arrivals, key=arrivals.get),
                "horizontal_distance_m": float(np.linalg.norm((position_m - centroid_m)[:2])),
            }
        )
    tail_start = max(max(row["arrivals"].values()) + row["duration_seconds"] for row in partial) + noise_tail_exclusion_seconds
    noise_span = (tail_start, bundle_capture_seconds(bundle))
    emissions = []
    for row in partial:
        nearest = row["nearest_node_id"]
        arrival = row["arrivals"][nearest]
        event = row["event"]
        emissions.append(
            LadderEmission(
                event_id=str(event["event_id"]),
                kind_name=kind_name,
                individual_id=str(event["individual_id"]),
                distance_m=float(row["distance_m"]),
                target_snr_db=row["clip"].target_snr_db,
                measured_snr_db=measured_in_band_snr_db(
                    bundle, nearest, (arrival, arrival + row["duration_seconds"]), noise_span, kind.analysis_band_hz
                ),
                source_level_db_spl_at_1m=float(event["level_db_spl_at_1m"]),
                position_m=tuple(float(value) for value in row["position_m"]),
                emission_start_seconds=row["emission_start_seconds"],
                duration_seconds=row["duration_seconds"],
                arrival_start_seconds_by_node=row["arrivals"],
                nearest_node_id=nearest,
                source_recording=None if row["clip"].source_recording is None else row["clip"].source_recording.name,
            )
        )
    return emissions


def _assert_not_clipped(bundle: CalibrationBundle, full_scale_fraction: float) -> None:
    for node_id in bundle_node_positions_m(bundle):
        audio, _ = bundle.node_audio(node_id)
        peak = float(np.max(np.abs(audio)))
        if peak >= full_scale_fraction:
            raise ValueError(f"{bundle.zip_path.name}: node {node_id} clipped (peak {peak:.4f}); lower the ladder levels")


def render_calibrated_ladder_bundle(
    kind_name: str,
    clips: list[LadderSourceClip],
    scene: LadderSceneConfig,
    work_directory: Path,
    noise_tail_exclusion_seconds: float,
) -> LadderBundle:
    scenario, cells = ladder_scenario(kind_name, clips, scene)
    probe = render_scenario_dict(scenario, work_directory / f"{kind_name}_calibration_pass.zip", seed=scene.seed)
    level_by_event_id: dict[str, float] = {}
    for emission in _emission_rows(probe, kind_name, cells, noise_tail_exclusion_seconds):
        if not emission.measured_snr_db >= scene.calibration_minimum_snr_db:
            raise ValueError(
                f"{kind_name} {emission.individual_id}: calibration pass SNR {emission.measured_snr_db:.1f} dB is below "
                f"{scene.calibration_minimum_snr_db} dB; raise calibration_source_level_db_spl_at_1m"
            )
        level_by_event_id[emission.individual_id] = (
            scene.calibration_source_level_db_spl_at_1m + emission.target_snr_db - emission.measured_snr_db
        )
    for source in scenario["sources"]:
        for call in source["calls"]:
            call["level_db_spl_at_1m"] = round(level_by_event_id[source["individual_id"]], 3)
    rendered = render_scenario_dict(scenario, work_directory / f"{kind_name}.zip", seed=scene.seed)
    _assert_not_clipped(rendered, scene.clipping_full_scale_fraction)
    return LadderBundle(
        kind_name=kind_name,
        bundle_path=rendered.zip_path,
        node_positions_m=bundle_node_positions_m(rendered),
        bundle_start_ns=int(rendered.manifest["time_window"]["start_ns"]),
        capture_seconds=bundle_capture_seconds(rendered),
        emissions=tuple(_emission_rows(rendered, kind_name, cells, noise_tail_exclusion_seconds)),
    )


def pcm16_wav_bytes(channels_first: np.ndarray, sample_rate_hz: int) -> bytes:
    """Interleaved PCM16 WAV, the inverse of ``CalibrationBundle.node_audio``."""
    pcm = np.clip(np.round(channels_first.T * PCM16_WRITE_SCALE), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels_first.shape[0])
        writer.setsampwidth(2)
        writer.setframerate(sample_rate_hz)
        writer.writeframes(pcm.tobytes())
    return buffer.getvalue()


def add_background_to_bundle(bundle_path: Path, out_path: Path, background: Background) -> Path:
    """Copy a bundle, adding ``background`` (independent per microphone) to every node's audio."""
    bundle = load_bundle(bundle_path)
    node_id_by_audio_file = {node["audio_file"]: node["node_id"] for node in bundle.manifest["nodes"]}
    rng = np.random.default_rng(background.seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path) as source_zip, zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as out_zip:
        for member in source_zip.infolist():
            node_id = node_id_by_audio_file.get(member.filename)
            if node_id is None:
                out_zip.writestr(member, source_zip.read(member.filename))
                continue
            audio, sample_rate_hz = bundle.node_audio(node_id)
            noise = render_background(background, audio.shape[0], audio.shape[1], rng, sample_rate_hz=sample_rate_hz)
            out_zip.writestr(member.filename, pcm16_wav_bytes(audio.astype(np.float64) + noise, sample_rate_hz))
    return out_path


def render_rain_noise_bundle(scene: LadderSceneConfig, background: Background, work_directory: Path) -> LadderBundle:
    """No source: the simulator's ambient floor plus ``background`` on every microphone."""
    scenario = build_distance_ladder_scenario([], seed=scene.seed, noise_tail_seconds=scene.rain_scene_seconds)
    scenario["name"] = f"long_range_ladder_{RAIN_SCENE_KIND_NAME}_s{scene.seed}"
    scenario["duration_s"] = scene.rain_scene_seconds
    scenario["devices"] = triangle_node_devices(scene)
    ambient = render_scenario_dict(scenario, work_directory / f"{RAIN_SCENE_KIND_NAME}_ambient.zip", seed=scene.seed)
    rained = load_bundle(add_background_to_bundle(ambient.zip_path, work_directory / f"{RAIN_SCENE_KIND_NAME}.zip", background))
    return LadderBundle(
        kind_name=RAIN_SCENE_KIND_NAME,
        bundle_path=rained.zip_path,
        node_positions_m=bundle_node_positions_m(rained),
        bundle_start_ns=int(rained.manifest["time_window"]["start_ns"]),
        capture_seconds=bundle_capture_seconds(rained),
    )
