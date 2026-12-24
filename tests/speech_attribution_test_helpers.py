"""Shared stand-ins for the S5 speech tests: a node registry with a tetra array,
a box zone matcher, an identity coordinate frame, a live track manager and
a buffer that serves a synthesised multichannel scene."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from minimappr.core.position_observation import PositionObservation
from minimappr.core.recent_solve_memory import RecentSolveMemory
from minimappr.core.speech_node_array_geometry import RegistrySpeechNodeArrayGeometryProvider
from minimappr.core.speech_node_only_attribution import NodeOnlySpeechTrackAttributor
from minimappr.core.speech_track_activity_sources import LiveTrackManagerActivitySource
from minimappr.core.speech_track_attribution import TrackOverlapSpeechTrackAttributor
from minimappr.models import NodeOrientation, TrackState, spatial_display_mode_for_detection

NS_PER_SECOND = 1_000_000_000
SPEED_OF_SOUND_MPS = 343.0
NODE_ID = "node-a"
NODE_POSITION_M = np.array([0.0, 0.0, 1.5])
# Regular tetrahedron, 5 cm edge, centred on the node position.
TETRA_OFFSETS_M = (0.05 / np.sqrt(8.0)) * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
SENSOR_IDS = tuple(f"{NODE_ID}:ch{index}" for index in range(4))


@dataclass
class StubSensorDescriptor:
    sensor_id: str
    node_id: str
    position_m: np.ndarray


class StubNodeRegistry:
    def __init__(self, *, node_id: str = NODE_ID, node_position_m=NODE_POSITION_M, yaw_deg: float = 0.0) -> None:
        self.node_id = node_id
        self.descriptors = [
            StubSensorDescriptor(sensor_id, node_id, np.asarray(node_position_m) + offset)
            for sensor_id, offset in zip(SENSOR_IDS, TETRA_OFFSETS_M)
        ]
        self.spec = SimpleNamespace(id=node_id, orientation=NodeOrientation(yaw_deg=yaw_deg))

    async def sensors_for_node(self, node_id: str):
        return [descriptor for descriptor in self.descriptors if descriptor.node_id == node_id]

    async def list_nodes(self):
        return [SimpleNamespace(spec=self.spec)]


class IdentityCoordinateFrame:
    """local_to_geo maps ENU x/y straight to lat/lon so zone boxes are in metres."""

    def local_to_geo(self, position_m):
        return SimpleNamespace(lat=float(position_m[0]), lon=float(position_m[1]))


@dataclass
class BoxZoneMatcher:
    # zone id -> (x_min, x_max, y_min, y_max) in the identity frame.
    boxes: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)

    async def match_geo_point(self, lat: float, lon: float, now_ns=None):
        return [
            zone_id
            for zone_id, (x_min, x_max, y_min, y_max) in sorted(self.boxes.items())
            if x_min <= lat <= x_max and y_min <= lon <= y_max
        ]

    async def read(self):
        return self

    def zone_polygons_geo(self):
        return [
            (zone_id, [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]])
            for zone_id, (x_min, x_max, y_min, y_max) in sorted(self.boxes.items())
        ]


class StubTrackManager:
    def __init__(self, tracks: list[TrackState] | None = None) -> None:
        self.tracks = list(tracks or [])

    async def snapshot(self, now_ns=None, *, include_hidden: bool = False):
        return list(self.tracks)


def make_track(
    track_id: str,
    *,
    position_m=(3.0, 0.0, 1.5),
    first_seen_ns: int = 9 * NS_PER_SECOND,
    last_seen_ns: int = 11 * NS_PER_SECOND,
    capability_tier: str = "full_3d",
    contributor_node_ids=(NODE_ID,),
    label: str = "speech",
    label_category: str = "human",
) -> TrackState:
    return TrackState(
        id=track_id,
        first_seen_ns=first_seen_ns,
        last_seen_ns=last_seen_ns,
        position_m=tuple(position_m),
        capability_tier=capability_tier,
        contributor_node_ids=list(contributor_node_ids),
        label=label,
        label_category=label_category,
    )


def make_solve(
    solve_id: str,
    position_m,
    *,
    range_mode: str = "range_asymptotic",
    ray_origin_m=tuple(NODE_POSITION_M),
    node_id: str = NODE_ID,
    sensor_ids=SENSOR_IDS,
    time_s: float = 10.5,
    range_observability: float | None = None,
) -> PositionObservation:
    """What ``PositionObservationPipeline`` sees of one solve; by default one array's far solve."""
    time_ns = int(time_s * NS_PER_SECOND)
    return PositionObservation(
        solve_id=solve_id,
        solve_origin="test",
        reporting_node_id=node_id,
        cluster_id=None,
        event_time_ns=time_ns,
        window_center_time_ns=time_ns,
        position_m=tuple(position_m),
        position_covariance_m2=None,
        reporting_modality="localized",
        spatial_display_mode=spatial_display_mode_for_detection(
            reporting_modality="localized",
            feature_summary={
                "localization_range_projection_mode": range_mode,
                "localization_range_observability": range_observability,
            },
        ),
        capability_tier="full_3d",
        contributing_sensor_count=len(sensor_ids),
        attempt_kind=None,
        event_triggered=True,
        range_projection_mode=range_mode,
        contributing_sensor_ids=tuple(sensor_ids),
        ray_origin_m=ray_origin_m,
    )


def remember_track_solve(memory: RecentSolveMemory, track: TrackState, *, range_mode: str = "range_refined") -> None:
    """One solve behind ``track``'s current position."""
    solve = make_solve(
        f"solve-of-{track.id}", track.position_m, range_mode=range_mode, time_s=track.last_seen_ns / NS_PER_SECOND
    )
    memory.remember(solve)
    memory.note_track(solve.solve_id, track.id)


def build_attributor(*, settings, tracks=(), zone_boxes=None, registry=None, extra_sources=(), recent_solves=None):
    """Without ``recent_solves``, every live track's position counts as measured."""
    if recent_solves is None:
        recent_solves = RecentSolveMemory()
        for track in tracks:
            remember_track_solve(recent_solves, track)
    registry = registry or StubNodeRegistry()
    zone_matcher = BoxZoneMatcher(dict(zone_boxes or {}))
    frame = IdentityCoordinateFrame()
    return TrackOverlapSpeechTrackAttributor(
        activity_sources=(
            *extra_sources,
            LiveTrackManagerActivitySource(
                track_manager=StubTrackManager(list(tracks)), recent_solves_getter=lambda: recent_solves
            ),
        ),
        node_geometry_provider=RegistrySpeechNodeArrayGeometryProvider(registry=registry),
        node_only_attributor=NodeOnlySpeechTrackAttributor(
            registry=registry, coordinate_frame_getter=lambda: frame, zone_matcher=zone_matcher
        ),
        zone_matcher=zone_matcher,
        coordinate_frame_getter=lambda: frame,
        speech_config_provider=settings.speech_config,
        recent_solves_getter=lambda: recent_solves,
    )


def propagate_point_source(source: np.ndarray, sample_rate_hz: int, source_position_m, microphone_positions_m) -> np.ndarray:
    """Near-field free-field capture (1/r, fractional delay via FFT), shape (M, N)."""
    sample_count = source.size
    fft_size = 2 * sample_count
    spectrum = np.fft.rfft(source, n=fft_size)
    frequencies_hz = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate_hz)
    distances = np.linalg.norm(np.asarray(microphone_positions_m) - np.asarray(source_position_m), axis=1)
    channels = [
        np.fft.irfft(spectrum * np.exp(-2j * np.pi * frequencies_hz * distance / SPEED_OF_SOUND_MPS) / distance, n=fft_size)[:sample_count]
        for distance in distances
    ]
    return np.stack(channels).astype(np.float32)


class ScriptedSceneBuffer:
    """``MultiSensorBuffer`` stand-in serving one fixed multichannel clip."""

    def __init__(self, channels: np.ndarray, sample_rate_hz: int) -> None:
        self.channels = np.asarray(channels, dtype=np.float32)
        self.sample_rate_hz = sample_rate_hz
        self.extract_calls = 0
        self.unpinned: list[str] = []

    def unpin(self, pin_id: str) -> None:
        self.unpinned.append(pin_id)

    async def extract_range_with_coverage(self, sensor_ids, start_ns, end_ns):
        self.extract_calls += 1
        channels = self.channels[: len(sensor_ids)]
        return channels, self.sample_rate_hz, {}, np.ones(channels.shape, dtype=np.bool_)
