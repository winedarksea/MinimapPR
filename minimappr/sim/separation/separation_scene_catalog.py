"""Catalog of separation scenes (``minimappr-sim/scenarios/separation/*.toml``).

The TOMLs are the source of truth for geometry and timing; this catalog says how each scene is
scored: which sources are targets, whether the scene gates or is only reported, and whether it
is equal-level (the pass-through acceptance applies). All scenes: one Sirith tetra at the origin
(``tetra-a``, 1.5 m up), real ``tests/fixtures/field_audio`` clips, 48 kHz, birds at node height
so azimuth separation equals angular separation. Open-air scenes: ground reflection, birds 10 m
out. The reverberant scene: a shoebox room (RT60 0.5 s, diffuse late tail coherent across the
tetra's capsules), birds 2.5 m out; its target stems include their own reverberation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from minimappr.sim.separation.separation_gate_config import SEPARATION_SCENARIO_DIRECTORY

SINGLE_TETRA_NODE_ID = "tetra-a"


class SceneGating(str, Enum):
    """``gated``: ratchet + acceptance apply. ``reported_not_gated``: scored and tabulated only
    (e.g. 15 deg, below what a 5 cm tetra can resolve). ``pending``: placeholder, no scenario yet."""

    GATED = "gated"
    REPORTED_NOT_GATED = "reported_not_gated"
    PENDING = "pending"


@dataclass(frozen=True)
class SeparationSceneSpec:
    """How one scene is scored. ``scored_source_ids`` are targets; every other stem (ambience
    segments, background noise) is an interferer reference only."""

    scene_id: str
    description: str
    scored_source_ids: tuple[str, ...]
    gating: SceneGating
    angular_separation_deg: float | None = None
    node_id: str = SINGLE_TETRA_NODE_ID
    pending_reason: str | None = None

    @property
    def scenario_path(self) -> Path:
        return SEPARATION_SCENARIO_DIRECTORY / f"{self.scene_id}.toml"

    @property
    def is_renderable(self) -> bool:
        return self.gating is not SceneGating.PENDING


def _two_bird_scene(separation_deg: int, gating: SceneGating) -> SeparationSceneSpec:
    return SeparationSceneSpec(
        scene_id=f"sep_two_birds_{separation_deg:03d}deg",
        description=f"robin 0 deg + tanager {separation_deg} deg, equal level, partial overlap",
        scored_source_ids=("amro-1", "scta-1"),
        gating=gating,
        angular_separation_deg=float(separation_deg),
    )


SEPARATION_SCENE_CATALOG: tuple[SeparationSceneSpec, ...] = (
    _two_bird_scene(15, SceneGating.REPORTED_NOT_GATED),
    _two_bird_scene(30, SceneGating.GATED),
    _two_bird_scene(60, SceneGating.GATED),
    _two_bird_scene(120, SceneGating.GATED),
    SeparationSceneSpec(
        scene_id="sep_three_birds",
        description="robin 0 / tanager 60 / white-throated sparrow 150 deg, equal level, staggered",
        scored_source_ids=("amro-1", "scta-1", "wtsp-1"),
        gating=SceneGating.GATED,
        angular_separation_deg=60.0,
    ),
    SeparationSceneSpec(
        scene_id="sep_same_species_pair",
        description="two white-throated sparrows countersinging the same song type 1 s apart, 60 deg apart",
        scored_source_ids=("wtsp-1", "wtsp-2"),
        gating=SceneGating.GATED,
        angular_separation_deg=60.0,
    ),
    SeparationSceneSpec(
        scene_id="sep_bird_diffuse_ambient",
        description="chipping sparrow 30 deg in 8 decorrelated forest-ambience segments on a 30 m ring",
        scored_source_ids=("chsp-1",),
        gating=SceneGating.GATED,
    ),
    SeparationSceneSpec(
        scene_id="sep_moving_and_perched",
        description="perched robin 0 deg + tanager flying a 10 m arc 120 -> 60 deg",
        scored_source_ids=("amro-1", "scta-1"),
        gating=SceneGating.GATED,
        angular_separation_deg=60.0,
    ),
    SeparationSceneSpec(
        scene_id="sep_two_birds_060deg_reverberant_room",
        description="robin 0 deg + tanager 60 deg, 2.5 m out in a 6 x 5 x 3 m room, RT60 0.5 s (plan: SIR >= 10 dB)",
        scored_source_ids=("amro-1", "scta-1"),
        gating=SceneGating.GATED,
        angular_separation_deg=60.0,
    ),
)


def renderable_scenes() -> list[SeparationSceneSpec]:
    return [scene for scene in SEPARATION_SCENE_CATALOG if scene.is_renderable]


def scene_by_id(scene_id: str) -> SeparationSceneSpec:
    for scene in SEPARATION_SCENE_CATALOG:
        if scene.scene_id == scene_id:
            return scene
    raise KeyError(f"unknown separation scene {scene_id!r}")


def select_scenes(scene_ids: tuple[str, ...] | None) -> list[SeparationSceneSpec]:
    """The named scenes (catalog order kept), or every renderable scene; pending scenes raise."""
    if scene_ids is None:
        return renderable_scenes()
    selected = [scene_by_id(scene_id) for scene_id in scene_ids]
    pending = [scene.scene_id for scene in selected if not scene.is_renderable]
    if pending:
        raise ValueError(f"pending scenes cannot be rendered yet: {pending}")
    return selected
