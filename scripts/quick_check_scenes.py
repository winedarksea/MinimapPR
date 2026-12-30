"""The scenes of ``scripts/quick_localization_check.py``, rendered once with this checkout's code.

Both builds solve the same files, so only the solver differs between them.
"""

from __future__ import annotations

import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.solver_route import scene_call
from tests.pair_weight_scenes import (
    HUMIDITY_FRACTION,
    SAMPLE_RATE_HZ,
    SNR_BANDS_DB,
    TEMPERATURE_C,
    SceneSpec,
    draw_scene,
    layout_of,
)
from tests.scene_path_effects import source_inside_network

# One tetra, three tetras, a mixed and a point network. "far" is left out: nothing there has a range.
ONE_NODE_LAYOUTS = ("tetra",)
NETWORK_LAYOUTS = ("tetra x3, 12 m", "tetra + 3 points, 40 m", "5 points, 30 m")
ONE_NODE_BANDS = ("near", "mid")
# A network's "central" sources lie within this share of its width from the middle, so that enough
# of them are inside it (the layouts' own "near" band is mostly outside).
NETWORK_BANDS = ("central", "mid")
CENTRAL_RANGE_SHARE_OF_SPREAD = 0.25
CENTRAL_NEAREST_M = 1.0
STATED_POSITION_ERROR_M = 1.5
NETWORK_CONDITIONS: dict[str, dict] = {
    "plain": {},
    "position error": {"node_position_error_std_m": STATED_POSITION_ERROR_M},
    "air and echo": {"air_movement": True, "partial_echo": True},
}
# One node has one condition and solves quickly, so it gets this many times the seeds.
ONE_NODE_SEED_FACTOR = 4
# Keeps the one-node scenes' extra seeds clear of every daily and fresh seed.
ONE_NODE_SEED_STRIDE = 1_000_003


@dataclass(frozen=True)
class ScoredScene:
    """What scoring needs of a scene; its audio stays in the file the builds read."""

    layout: str
    range_band: str
    snr_band: str
    seed: int
    condition: str
    one_node: bool
    inside: bool
    source_m: np.ndarray
    sensor_positions: dict[str, np.ndarray]

    @property
    def cluster(self) -> tuple:
        """The conditions of one draw share layout, source and noise, so they are not independent."""
        return self.layout, self.range_band, self.snr_band, self.seed

    @property
    def place(self) -> str:
        if self.one_node:
            return "one node"
        return "inside" if self.inside else "outside"


def _source_range_m(layout: str, range_band: str) -> tuple[float, float] | None:
    if range_band != "central":
        return None
    return CENTRAL_NEAREST_M, CENTRAL_RANGE_SHARE_OF_SPREAD * layout_of(layout).spread_m


def scene_specs(first_seed: int, seeds: int) -> list[tuple[str, SceneSpec]]:
    specs = []
    for layout in (*ONE_NODE_LAYOUTS, *NETWORK_LAYOUTS):
        one_node = layout in ONE_NODE_LAYOUTS
        conditions = {"plain": {}} if one_node else NETWORK_CONDITIONS
        for index in range(seeds * (ONE_NODE_SEED_FACTOR if one_node else 1)):
            seed = first_seed + index % seeds + ONE_NODE_SEED_STRIDE * (index // seeds)
            specs += [
                (condition, SceneSpec(layout, range_band, snr_band, seed, source_range_m=_source_range_m(layout, range_band), **effects))
                for range_band in (ONE_NODE_BANDS if one_node else NETWORK_BANDS)
                for snr_band in SNR_BANDS_DB
                for condition, effects in conditions.items()
            ]
    return specs


def _render(task: tuple[int, str, SceneSpec, Path]) -> ScoredScene:
    index, condition, spec, directory = task
    scene = draw_scene(spec)
    call = scene_call(scene, sample_rate_hz=SAMPLE_RATE_HZ, temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION)
    (directory / f"{index:05d}.pkl").write_bytes(pickle.dumps(call, protocol=pickle.HIGHEST_PROTOCOL))
    return ScoredScene(
        spec.layout, spec.range_band, spec.snr_band, spec.seed, condition, len(layout_of(spec.layout).node_offsets_m) == 1,
        source_inside_network(scene.sensor_positions, scene.sensor_node_ids, scene.source_m),
        scene.source_m, scene.sensor_positions,
    )


def render_scenes(first_seed: int, seeds: int, directory: Path, pool: ProcessPoolExecutor) -> list[ScoredScene]:
    """Writes one solver call per scene into ``directory``; the list is in file order."""
    tasks = [(index, condition, spec, directory) for index, (condition, spec) in enumerate(scene_specs(first_seed, seeds))]
    return list(pool.map(_render, tasks, chunksize=2))
