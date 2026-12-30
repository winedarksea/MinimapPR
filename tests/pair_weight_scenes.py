"""Random acoustic scenes with known pair TDOAs, for scripts/measure_pair_timing_weights.py.

One seed gives one scene: a layout, a source position and sound, node clock
errors, noise and (for half the scenes) echoes. It renders what every microphone
hears in the event window the live solve would cut, on the nodes' own clocks.
There is no trigger, so results do not move with the trigger settings.

Noise is half per-microphone hiss and half ambient sound from many directions,
so nearby microphones share part of it, as outdoors. Echoes are image sources
at fixed points in space: every microphone hears each one from its true place.

``noise_history_seconds`` adds what the microphones heard just before the window, at the
window's scale. The noise can also be a real outdoor recording (``recorded_outdoor_noise``);
then a call has the level of each real microphone. ``capsule_errors`` gives the simulated call the gain, phase and position errors
of real capsules, which a recording already contains.

With ``site_errors`` the solver's sound speed and node positions are wrong, and
there is wind, by the amounts of ``tests/outlier_error_scenes.py``. ``air_movement``,
``partial_echo`` and ``node_position_error_std_m`` are described in ``scene_path_effects``.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from minimappr.core.localization_event_timing import CrossNodeGeometry, EventTimingConfig, derive_event_timing
from minimappr.core.sound_speed import speed_of_sound_mps
from minimappr.sim.long_range_ladder_config import SyntheticSourceConfig
from minimappr.sim.long_range_ladder_sources import synthetic_impulse
from tests import outdoor_scene_sounds, recorded_outdoor_noise
from tests.helpers import SIRITH_TETRA_SENSOR_OFFSETS_M
from tests.outlier_error_scenes import (
    NODE_POSITION_STD_M,
    SOUND_SPEED_ERROR_FRACTION,
    VERTICAL_POSITION_STD_M,
    WIND_STD_MPS,
)
from tests.range_matrix_cells import PLANAR_SENSOR_OFFSETS_BODY_M
from tests.scene_path_effects import air_movement_delays_s, effect_rng, partial_echoes

SAMPLE_RATE_HZ = 48_000
TEMPERATURE_C = 20.0
HUMIDITY_FRACTION = 0.5
SOUND_SPEED_MPS = speed_of_sound_mps(TEMPERATURE_C, HUMIDITY_FRACTION)
NODE_LOCAL_WINDOW_SECONDS = 0.08
MAX_CROSS_NODE_LAG_SECONDS = 10.0

POINT_OFFSETS_M = ((0.0, 0.0, 0.0),)
_TETRA, _PLANAR, _POINT = SIRITH_TETRA_SENSOR_OFFSETS_M, PLANAR_SENSOR_OFFSETS_BODY_M, POINT_OFFSETS_M


@dataclass(frozen=True)
class Layout:
    node_offsets_m: tuple[tuple[tuple[float, float, float], ...], ...]
    # Site diameter; 0 = one node.
    spread_m: float
    range_bands_m: dict[str, tuple[float, float]]
    # Which recorded channels a one-node layout has; None: no recorded noise fits it.
    tetra_channels: tuple[int, ...] | None = None


# Ranges are from the layout's centroid. "far" is where range is weak or gone.
LAYOUTS: dict[str, Layout] = {
    "tetra": Layout((_TETRA,), 0.0, {"near": (2, 15), "mid": (15, 120), "far": (120, 1000)}, (0, 1, 2, 3)),
    # The live node solves in the plane without its weak channel 2, which is a base microphone by
    # the current channel order (the top one is channel 3).
    "tetra, 3 mics": Layout((tuple(_TETRA[channel] for channel in (0, 1, 3)),), 0.0, {"near": (2, 15), "mid": (15, 120), "far": (120, 1000)}, (0, 1, 3)),
    "planar": Layout((_PLANAR,), 0.0, {"near": (2, 15), "mid": (15, 120), "far": (120, 1000)}),
    "tetra x3, 12 m": Layout((_TETRA,) * 3, 12.0, {"near": (2, 8), "mid": (8, 60), "far": (60, 1000)}),
    "tetra + 3 points, 40 m": Layout((_TETRA, _POINT, _POINT, _POINT), 40.0, {"near": (3, 20), "mid": (20, 120), "far": (120, 1000)}),
    "5 points, 30 m": Layout((_POINT,) * 5, 30.0, {"near": (3, 15), "mid": (15, 90), "far": (90, 1000)}),
    "5 points, 200 m": Layout((_POINT,) * 5, 200.0, {"near": (10, 100), "mid": (100, 400), "far": (400, 2000)}),
    "7 points, 100 m": Layout((_POINT,) * 7, 100.0, {"near": (5, 50), "mid": (50, 250), "far": (250, 1500)}),
    "5 points, 1 km": Layout((_POINT,) * 5, 1000.0, {"near": (50, 500), "mid": (500, 1500), "far": (1500, 3000)}),
    "3 points, 100 m": Layout((_POINT,) * 3, 100.0, {"near": (5, 50), "mid": (50, 250), "far": (250, 1500)}),
}
# Named by a scene, but not part of the default sweeps over ``LAYOUTS``: the region coverage rows.
COVERAGE_LAYOUTS: dict[str, Layout] = {
    "5 points, 60 m": Layout((_POINT,) * 5, 60.0, {"around": (5, 60)}),
    "3 tetras, 50 m": Layout((_TETRA,) * 3, 50.0, {"around": (5, 50)}),
}
SNR_BANDS_DB = {"faint": (-6.0, 4.0), "medium": (4.0, 14.0), "strong": (14.0, 30.0)}
CLOCK_STD_SECONDS = {"gps": 1.0e-6, "holdover": 1.0e-4, "ntp": 2.0e-3}
MIXED_CLOCKS = "gps+ntp"
CLOCK_CLASSES = (*CLOCK_STD_SECONDS, MIXED_CLOCKS)
CLOCK_CLASS_PROBABILITIES = (0.5, 0.15, 0.2, 0.15)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
RECORDED_SOURCES = {
    "chip": FIXTURES / "field_audio" / "chsp_trill_xc320440.wav",
    "whistle": FIXTURES / "field_audio" / "wtsp_whistle_xc569523.wav",
    "song": FIXTURES / "field_audio" / "rbgr_song_xc133913.wav",
    "caw": FIXTURES / "field_audio" / "amcr_caw_xc682428.wav",
    "speech": FIXTURES / "room_audio" / "talker_b_hynes_daffodils.wav",
}
SOURCE_KINDS = (*RECORDED_SOURCES, "owl", "impulse")
# Loud parts of a recording: window level within this of its loudest window.
LOUD_WINDOW_DB = 8.0

MINIMUM_NODE_SPACING_FRACTION = 0.25
SOURCE_HEIGHT_M = (1.0, 20.0)
NODE_HEIGHT_M = (1.2, 6.0)
ONSET_IN_WINDOW_SECONDS = (0.005, 0.04)
AMBIENT_DIRECTION_COUNT = 12
ECHO_COUNT = 24
ECHO_DECAY_SECONDS = 0.05
DIRECT_TO_ECHO_RATIO_DB = (0.0, 10.0)
CAPSULE_GAIN_STD_DB = 1.0
CAPSULE_PHASE_STD_DEG = 5.0
CAPSULE_POSITION_STD_M = 0.001
# Noise kinds that are recordings of one node.
FIELD_NOISE_KINDS = tuple(recorded_outdoor_noise.NOISE_SETS)


@dataclass(frozen=True)
class SceneSpec:
    layout: str
    range_band: str
    snr_band: str
    seed: int
    # None draws one of ``SOURCE_KINDS``; otherwise that kind or one of ``outdoor_scene_sounds``.
    source_kind: str | None = None
    # "white", an ``outdoor_scene_sounds.NOISE_KINDS`` background or one of ``FIELD_NOISE_KINDS``.
    noise_kind: str = "white"
    site_errors: bool = False
    # None draws one of ``CLOCK_CLASSES``.
    clock_class: str | None = None
    noise_history_seconds: float = 0.0
    # One of ``recorded_outdoor_noise.CHANNEL_READINGS``.
    channel_reading: str = "as stored"
    capsule_errors: bool = False
    # One random delay per node: moving air between source and node.
    air_movement: bool = False
    # One or two nodes hear a weak direct sound and a strong echo.
    partial_echo: bool = False
    # Every node is really off its stated position by a draw of this per-axis size, and states it.
    node_position_error_std_m: float = 0.0
    # None draws whether the shared echoes are there.
    echoes: bool | None = None
    # Horizontal range from the centroid; None: the layout's range band of this name.
    source_range_m: tuple[float, float] | None = None


def layout_of(name: str) -> Layout:
    return LAYOUTS.get(name) or COVERAGE_LAYOUTS[name]


@dataclass
class PairWeightScene:
    spec: SceneSpec
    source_kind: str
    clock_class: str
    echoes: bool
    source_m: np.ndarray
    sensor_positions: dict[str, np.ndarray]
    sensor_node_ids: dict[str, str]
    sensor_clock_std_s: dict[str, float]
    sensor_windows: dict[str, np.ndarray]
    # Arrival on the node's own clock: what a perfect timing measurement returns.
    stamped_arrival_s: dict[str, float]
    sensor_snr_db: dict[str, float]
    # What a node states about its position; 0 = exact.
    node_position_std_m: float
    # What each microphone heard up to the first sample of its window; empty without a history.
    sensor_noise_history: dict[str, np.ndarray]
    # The recording behind the noise: scenes from one recording are not independent.
    noise_recording: str | None = None

    def true_tdoa_s(self, sensor_a: str, sensor_b: str) -> float:
        return self.stamped_arrival_s[sensor_a] - self.stamped_arrival_s[sensor_b]

    def aperture_m(self) -> float:
        positions = list(self.sensor_positions.values())
        return max(float(np.linalg.norm(a - b)) for a, b in itertools.combinations(positions, 2))


@functools.lru_cache(maxsize=None)
def _recording(path: Path) -> np.ndarray:
    rate_hz, samples = wavfile.read(path)
    if rate_hz != SAMPLE_RATE_HZ:
        raise ValueError(f"{path}: expected {SAMPLE_RATE_HZ} Hz, got {rate_hz}")
    return samples.astype(np.float64)


def _faded(samples: np.ndarray, fade_seconds: float = 0.005) -> np.ndarray:
    count = int(fade_seconds * SAMPLE_RATE_HZ)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(count) / count)
    faded = samples.copy()
    faded[:count] *= ramp
    faded[-count:] *= ramp[::-1]
    return faded


def _owl_hoot(rng: np.random.Generator) -> np.ndarray:
    times = np.arange(int(rng.uniform(0.2, 0.45) * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
    pitch_hz = rng.uniform(300.0, 550.0) * (1.0 + 0.04 * np.sin(np.pi * times / times[-1]))
    phase = 2.0 * np.pi * np.cumsum(pitch_hz) / SAMPLE_RATE_HZ
    return _faded(np.sin(phase) + 0.2 * np.sin(2.0 * phase) + 0.05 * np.sin(3.0 * phase), 0.03)


def source_waveform(kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind in outdoor_scene_sounds.SOURCES:
        return _faded(outdoor_scene_sounds.SOURCES[kind](SAMPLE_RATE_HZ, rng), 0.03)
    if kind == "owl":
        return _owl_hoot(rng)
    if kind == "impulse":
        return synthetic_impulse(SyntheticSourceConfig(random_seed=int(rng.integers(1 << 30)))).astype(np.float64)
    recording = _recording(RECORDED_SOURCES[kind])
    window = int(NODE_LOCAL_WINDOW_SECONDS * SAMPLE_RATE_HZ)
    levels = np.sqrt(np.mean(recording[: recording.size // window * window].reshape(-1, window) ** 2, axis=1))
    loud = np.flatnonzero(levels >= levels.max() * 10.0 ** (-LOUD_WINDOW_DB / 20.0))
    start = int(rng.choice(loud)) * window
    return _faded(recording[start : start + int(rng.uniform(0.06, 0.5) * SAMPLE_RATE_HZ)])


def _energy_band_hz(waveform: np.ndarray) -> tuple[float, float]:
    """The band holding the middle 90 % of the energy, at least 200 Hz wide."""
    power = np.abs(np.fft.rfft(waveform)) ** 2
    cumulative = np.cumsum(power) / np.sum(power)
    frequencies_hz = np.fft.rfftfreq(waveform.size, 1.0 / SAMPLE_RATE_HZ)
    low, high = (float(frequencies_hz[np.searchsorted(cumulative, q)]) for q in (0.05, 0.95))
    return max(50.0, min(low, 0.5 * (low + high) - 100.0)), max(high, 0.5 * (low + high) + 100.0)


def _air_absorption_db_per_m(frequencies_hz: np.ndarray) -> np.ndarray:
    """Fit of ISO 9613-1 at 20 C / 50 % RH: 0.005 dB/m at 1 kHz, 0.1 at 8 kHz."""
    return 0.005 * (frequencies_hz / 1000.0) ** 1.44


def _node_positions(layout: Layout, rng: np.random.Generator) -> np.ndarray:
    count = len(layout.node_offsets_m)
    if count == 1:
        return np.array([[0.0, 0.0, 1.5]])
    while True:
        horizontal = 0.5 * layout.spread_m * np.sqrt(rng.random(count))[:, None]
        angles = rng.uniform(0.0, 2.0 * np.pi, count)
        xy = horizontal * np.column_stack((np.cos(angles), np.sin(angles)))
        gaps = [float(np.linalg.norm(a - b)) for a, b in itertools.combinations(xy, 2)]
        if min(gaps) >= MINIMUM_NODE_SPACING_FRACTION * layout.spread_m / np.sqrt(count) and max(gaps) >= 0.5 * layout.spread_m:
            return np.column_stack((xy, rng.uniform(*NODE_HEIGHT_M, count)))


def _node_clock_std_s(clock_class: str, node_count: int) -> list[float]:
    if clock_class == MIXED_CLOCKS:
        return [CLOCK_STD_SECONDS["gps" if index % 2 == 0 else "ntp"] for index in range(node_count)]
    return [CLOCK_STD_SECONDS[clock_class]] * node_count


def _event_window_seconds(cross_node_baseline_m: float) -> float:
    config = EventTimingConfig(
        node_local_window_seconds=NODE_LOCAL_WINDOW_SECONDS,
        coverage_wait_enabled=True,
        explicit_coverage_total_cap_seconds=0.0,
        coverage_delivery_margin_seconds=0.0,
        clock_margin_sigma=0.0,
        max_cross_node_lag_seconds=MAX_CROSS_NODE_LAG_SECONDS,
        max_buffer_seconds=float("inf"),
    )
    geometry = CrossNodeGeometry(cross_node_baseline_m) if cross_node_baseline_m > 0.0 else None
    return derive_event_timing(geometry, SOUND_SPEED_MPS, config).event_span_seconds


def _noise(positions: np.ndarray, node_index: np.ndarray, samples: int, rng: np.random.Generator) -> np.ndarray:
    """Half hiss, half ambient (white, from many directions; independent between nodes)."""
    noise = rng.standard_normal((len(positions), samples))
    frequencies_hz = np.fft.rfftfreq(samples, 1.0 / SAMPLE_RATE_HZ)
    for node in np.unique(node_index):
        members = np.flatnonzero(node_index == node)
        if members.size == 1:
            noise[members] *= np.sqrt(2.0)
            continue
        directions = rng.standard_normal((AMBIENT_DIRECTION_COUNT, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        delays_s = positions[members] @ directions.T / SOUND_SPEED_MPS
        waves = np.fft.rfft(rng.standard_normal((AMBIENT_DIRECTION_COUNT, samples)), axis=1) / np.sqrt(AMBIENT_DIRECTION_COUNT)
        for row, member in enumerate(members):
            shifted = np.sum(waves * np.exp(2j * np.pi * frequencies_hz * delays_s[row][:, None]), axis=0)
            noise[member] += np.fft.irfft(shifted, n=samples)
    return noise


def _band_rms(noise: np.ndarray, band_hz: tuple[float, float]) -> float:
    """Median over the microphones of the noise RMS inside the band."""
    frequencies_hz = np.fft.rfftfreq(noise.shape[1], 1.0 / SAMPLE_RATE_HZ)
    kept = (frequencies_hz >= band_hz[0]) & (frequencies_hz <= band_hz[1])
    power = 2.0 * np.sum(np.abs(np.fft.rfft(noise, axis=1)[:, kept]) ** 2, axis=1) / noise.shape[1] ** 2
    return float(np.sqrt(np.median(power)))


def _paths(source_m: np.ndarray, centroid_m: np.ndarray, echoes: bool, rng: np.random.Generator) -> list[tuple[np.ndarray, float]]:
    """(image position, amplitude at 1 m) per path, the direct one first."""
    paths = [(source_m, 1.0)]
    if not echoes:
        return paths
    direct_range_m = float(np.linalg.norm(source_m - centroid_m))
    extra_delays_s = rng.exponential(ECHO_DECAY_SECONDS, ECHO_COUNT) + 0.001
    amplitudes = np.exp(-extra_delays_s / (2.0 * ECHO_DECAY_SECONDS)) * rng.choice([-1.0, 1.0], ECHO_COUNT)
    ratio_db = rng.uniform(*DIRECT_TO_ECHO_RATIO_DB)
    amplitudes *= 10.0 ** (-ratio_db / 20.0) / np.sqrt(np.sum(amplitudes**2))
    directions = rng.standard_normal((ECHO_COUNT, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    for direction, delay_s, amplitude in zip(directions, extra_delays_s, amplitudes):
        image_range_m = direct_range_m + delay_s * SOUND_SPEED_MPS
        paths.append((centroid_m + direction * image_range_m, float(amplitude) * image_range_m / direct_range_m))
    return paths


def _site_errors(spec: SceneSpec, node_count: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Node shifts (m), true sound speed and wind (m/s). Their own random stream, so a
    scene is otherwise the same with and without them."""
    if not spec.site_errors:
        return np.zeros((node_count, 3)), SOUND_SPEED_MPS, np.zeros(3)
    rng = np.random.default_rng([spec.seed, *map(ord, spec.layout + spec.range_band + spec.snr_band + "site")])
    shifts_m = rng.standard_normal((node_count, 3)) * (NODE_POSITION_STD_M, NODE_POSITION_STD_M, VERTICAL_POSITION_STD_M)
    sound_speed_mps = SOUND_SPEED_MPS * (1.0 + SOUND_SPEED_ERROR_FRACTION * rng.standard_normal())
    return shifts_m, sound_speed_mps, np.append(WIND_STD_MPS * rng.standard_normal(2), 0.0)


def _capsule_errors(spec: SceneSpec, sensor_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Complex gain and displacement (m) per microphone, from their own random stream."""
    if not spec.capsule_errors:
        return np.ones(sensor_count), np.zeros((sensor_count, 3))
    rng = np.random.default_rng([spec.seed, *map(ord, spec.layout + spec.range_band + spec.snr_band + "capsule")])
    gain = 10.0 ** (CAPSULE_GAIN_STD_DB * rng.standard_normal(sensor_count) / 20.0)
    phase = np.radians(CAPSULE_PHASE_STD_DEG) * rng.standard_normal(sensor_count)
    return gain * np.exp(1j * phase), CAPSULE_POSITION_STD_M * rng.standard_normal((sensor_count, 3))


def _scene_noise(
    spec: SceneSpec, positions: np.ndarray, node_index: np.ndarray, samples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, str | None]:
    """(noise, each microphone's sensitivity, recording it comes from)."""
    if spec.noise_kind == "white":
        return _noise(positions, node_index, samples, rng), np.ones(len(positions)), None
    if spec.noise_kind not in FIELD_NOISE_KINDS:
        noise = outdoor_scene_sounds.background(
            spec.noise_kind, positions, node_index, samples, SAMPLE_RATE_HZ, SOUND_SPEED_MPS, rng
        )
        return noise, np.ones(len(positions)), None
    if layout_of(spec.layout).tetra_channels is None:
        raise ValueError(f"{spec.noise_kind!r} noise is one tetra node's; {spec.layout!r} is not one")
    noise, sensitivity, recording = recorded_outdoor_noise.draw_stretch(spec.noise_kind, samples, spec.channel_reading, rng)
    heard = _heard_positions(spec)
    return noise[heard], sensitivity[heard], recording


def _node_offsets_m(spec: SceneSpec) -> tuple[tuple, ...]:
    """A layout without some recorded channel lacks the microphone that channel belongs to in the scene's reading."""
    layout = layout_of(spec.layout)
    if spec.noise_kind not in FIELD_NOISE_KINDS or layout.tetra_channels is None:
        return layout.node_offsets_m
    return (tuple(_TETRA[position] for position in _heard_positions(spec)),)


def _heard_positions(spec: SceneSpec) -> list[int]:
    reading = recorded_outdoor_noise.CHANNEL_READINGS[spec.channel_reading]
    return [position for position, channel in enumerate(reading) if channel in layout_of(spec.layout).tetra_channels]


def draw_scene(spec: SceneSpec) -> PairWeightScene:
    rng = np.random.default_rng([spec.seed, *map(ord, spec.layout + spec.range_band + spec.snr_band)])
    layout = layout_of(spec.layout)
    source_kind = str(rng.choice(SOURCE_KINDS)) if spec.source_kind is None else spec.source_kind
    echoes = bool(rng.random() < 0.5)
    if spec.echoes is not None:
        echoes = spec.echoes
    nodes_m = _node_positions(layout, rng)
    clock_class = "gps" if len(nodes_m) == 1 else str(rng.choice(CLOCK_CLASSES, p=CLOCK_CLASS_PROBABILITIES))
    if spec.clock_class is not None and len(nodes_m) > 1:
        clock_class = spec.clock_class
    node_clock_std_s = _node_clock_std_s(clock_class, len(nodes_m))
    node_clock_error_s = [std_s * rng.standard_normal() for std_s in node_clock_std_s]

    sensor_ids, positions, node_index = [], [], []
    for node, offsets in enumerate(_node_offsets_m(spec)):
        for channel, offset in enumerate(offsets):
            sensor_ids.append(f"node-{node}:{channel}")
            positions.append(nodes_m[node] + np.asarray(offset))
            node_index.append(node)
    positions_m, nodes_of_sensors = np.vstack(positions), np.asarray(node_index)
    centroid_m = positions_m.mean(axis=0)

    low_m, high_m = spec.source_range_m or layout.range_bands_m[spec.range_band]
    horizontal_range_m = float(np.exp(rng.uniform(np.log(low_m), np.log(high_m))))
    azimuth = rng.uniform(0.0, 2.0 * np.pi)
    source_m = np.array([
        centroid_m[0] + horizontal_range_m * np.cos(azimuth),
        centroid_m[1] + horizontal_range_m * np.sin(azimuth),
        rng.uniform(SOURCE_HEIGHT_M[0], min(SOURCE_HEIGHT_M[1], 1.5 + horizontal_range_m)),
    ])

    baselines = np.linalg.norm(nodes_m[:, None] - nodes_m[None], axis=2)
    window_seconds = _event_window_seconds(float(baselines.max()))
    samples = int(round(window_seconds * SAMPLE_RATE_HZ))
    waveform = source_waveform(source_kind, rng)
    band_hz = _energy_band_hz(waveform)

    node_shifts_m, true_sound_speed_mps, wind_mps = _site_errors(spec, len(nodes_m))
    capsule_gains, capsule_shifts_m = _capsule_errors(spec, len(positions_m))
    scene_name = spec.layout + spec.range_band + spec.snr_band
    if spec.node_position_error_std_m > 0.0:
        shift_rng = effect_rng(spec.seed, scene_name, "node position")
        node_shifts_m = node_shifts_m + spec.node_position_error_std_m * shift_rng.standard_normal((len(nodes_m), 3))
    true_positions_m = positions_m + node_shifts_m[nodes_of_sensors] + capsule_shifts_m
    node_echoes = (
        partial_echoes(source_m, nodes_m + node_shifts_m, true_sound_speed_mps, effect_rng(spec.seed, scene_name, "partial echo"))
        if spec.partial_echo else {}
    )
    node_air_delays_s = (
        air_movement_delays_s(np.linalg.norm(nodes_m + node_shifts_m - source_m, axis=1), effect_rng(spec.seed, scene_name, "air"))
        if spec.air_movement else np.zeros(len(nodes_m))
    )

    def travel_seconds(from_m: np.ndarray, to_m: np.ndarray) -> float:
        path_m = to_m - from_m
        length_m = float(np.linalg.norm(path_m))
        return length_m / (true_sound_speed_mps + float(wind_mps @ path_m) / max(length_m, 1.0e-9))

    ranges_m = np.linalg.norm(true_positions_m - source_m, axis=1)
    air_delays_s = node_air_delays_s[nodes_of_sensors]
    travel_s = np.array([travel_seconds(source_m, position) for position in true_positions_m]) + air_delays_s
    clock_errors_s = np.asarray(node_clock_error_s)[nodes_of_sensors]
    first_arrival_s = float(travel_s.min())
    lag_beyond_s = 0.5 * (window_seconds - NODE_LOCAL_WINDOW_SECONDS)
    window_start_s = first_arrival_s - lag_beyond_s - rng.uniform(*ONSET_IN_WINDOW_SECONDS)

    # Long enough that a late arrival's tail never wraps into the window.
    fft_length = samples + 2 * waveform.size + int((float(np.ptp(ranges_m)) / SOUND_SPEED_MPS + 1.0) * SAMPLE_RATE_HZ)
    frequencies_hz = np.fft.rfftfreq(fft_length, 1.0 / SAMPLE_RATE_HZ)
    waveform_spectrum = np.fft.rfft(waveform, n=fft_length)
    if spec.noise_kind in FIELD_NOISE_KINDS:
        waveform_spectrum[frequencies_hz > recorded_outdoor_noise.CALL_CEILING_HZ] = 0.0
        band_hz = (band_hz[0], min(band_hz[1], recorded_outdoor_noise.CALL_CEILING_HZ))
    absorption_db = _air_absorption_db_per_m(frequencies_hz)
    paths = _paths(source_m, centroid_m, echoes, rng)
    # The spectrum is delayed by the pre-window part too, then cut.
    lead_samples = waveform.size
    received = np.empty((len(positions_m), samples))
    direct_levels = np.empty(len(positions_m))
    onset_samples = int(NODE_LOCAL_WINDOW_SECONDS * SAMPLE_RATE_HZ)
    for index, position in enumerate(true_positions_m):
        transfer = np.zeros(frequencies_hz.size, dtype=complex)
        direct_gain, *echo = node_echoes.get(node_index[index], (1.0,))
        heard_paths = paths if not echo else [*paths, tuple(echo)]
        for path_index, (image_m, amplitude) in enumerate(heard_paths):
            path_m = float(np.linalg.norm(image_m - position))
            delay_s = (travel_seconds(image_m, position) + air_delays_s[index] + clock_errors_s[index]
                       - window_start_s + lead_samples / SAMPLE_RATE_HZ)
            gain = amplitude / max(path_m, 0.1) * 10.0 ** (-absorption_db * path_m / 20.0)
            heard_gain = gain * direct_gain if path_index == 0 else gain
            transfer += heard_gain * capsule_gains[index] * np.exp(-2j * np.pi * frequencies_hz * delay_s)
            if path_index == 0:
                direct = np.fft.irfft(waveform_spectrum * gain, n=fft_length)[: min(onset_samples, waveform.size)]
                direct_levels[index] = np.sqrt(np.mean(direct**2))
        received[index] = np.fft.irfft(waveform_spectrum * transfer, n=fft_length)[lead_samples : lead_samples + samples]

    history_samples = int(round(spec.noise_history_seconds * SAMPLE_RATE_HZ))
    noise, sensitivity, noise_recording = _scene_noise(spec, positions_m, nodes_of_sensors, history_samples + samples, rng)
    history, noise = noise[:, :history_samples], noise[:, history_samples:]
    received *= sensitivity[:, None]
    # The scene's level is set from what the nodes would hear with nothing in the way.
    direct_levels *= sensitivity
    heard_direct_levels = direct_levels * [node_echoes.get(node, (1.0,))[0] for node in node_index]
    if spec.noise_kind == "white":
        noise_in_band_rms = np.sqrt(2.0 * (min(band_hz[1], SAMPLE_RATE_HZ / 2) - band_hz[0]) / (SAMPLE_RATE_HZ / 2))
    else:
        noise_in_band_rms = _band_rms(noise, band_hz)
    nearest_snr_db = float(rng.uniform(*SNR_BANDS_DB[spec.snr_band]))
    level = 10.0 ** (nearest_snr_db / 20.0) * noise_in_band_rms / float(direct_levels.max())
    received = received * level + noise
    peak = np.max(np.abs(received)) * 2.0
    received /= peak
    return PairWeightScene(
        spec=spec,
        source_kind=source_kind,
        clock_class=clock_class,
        echoes=echoes,
        source_m=source_m,
        sensor_positions=dict(zip(sensor_ids, positions_m)),
        sensor_node_ids={sensor_id: f"node-{node}" for sensor_id, node in zip(sensor_ids, node_index)},
        sensor_clock_std_s={sensor_id: node_clock_std_s[node] for sensor_id, node in zip(sensor_ids, node_index)},
        sensor_windows=dict(zip(sensor_ids, received.astype(np.float32))),
        stamped_arrival_s=dict(zip(sensor_ids, travel_s + clock_errors_s)),
        sensor_snr_db=dict(zip(sensor_ids, 20.0 * np.log10(np.maximum(heard_direct_levels * level, 1e-30) / noise_in_band_rms))),
        node_position_std_m=spec.node_position_error_std_m or (
            NODE_POSITION_STD_M if spec.site_errors and len(nodes_m) > 1 else 0.0
        ),
        sensor_noise_history=dict(zip(sensor_ids, (history / peak).astype(np.float32))) if history_samples else {},
        noise_recording=noise_recording,
    )
