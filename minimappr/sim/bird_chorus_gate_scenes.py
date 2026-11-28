"""Bird chorus gate scenes: 2-6 overlapping callers built from the tracked
xeno-canto clips in ``tests/fixtures/field_audio/``.

Every scene uses the species-gate layout (three tetras on the 20 m triangle,
``fixture_audio_scenarios.SPECIES_GATE_NODE_POSITIONS_M``) so the scenes
differ only in who sings when and where:

* ``four_bird_real_audio``: the S-gate real-audio scene
  (``server_track_gate.FIXTURE_SCENE``: robin, tanager, grosbeak, sparrow,
  two sequential bouts each). Wave 1's flip bar is scored here.
* ``same_band_trill_pair``: Chipping Sparrow and Dark-eyed Junco (manifest
  ``same_band_group = "trill_chsp_deju"``) overlapping, 8 m apart.
* ``countersinging_pair``: two Chipping Sparrows 15.6 m apart answering
  each other (alternating, never overlapping): individuals of one species
  separated only by position and time.
* ``three_caller_overlap`` / ``six_caller_chorus``: staggered overlapping
  callers of different species.

A scene's length is at least ``minimum_scene_seconds``: the scheduled survey
render covers 30 s, so a shorter scene would never complete one and its
"survey-render recall" would measure the scene, not the pipeline.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from minimappr.sim.fixture_audio_scenarios import (
    SPECIES_GATE_NODE_POSITIONS_M,
    SPECIES_GATE_PERCHES_M,
    FixtureBirdClip,
    # Private builders reused on purpose: chorus scenes must share the species
    # gate's site, propagation and source levels exactly.
    _base_scenario,
    _bird_source,
    build_species_gate_scenario,
    load_fixture_bird_clips,
    render_scenario_bundle,
    scenario_to_toml,
)
from minimappr.sim.rust_build_artifacts import locate_or_build_sim_binary
from minimappr.sim.server_track_gate import FIXTURE_SCENE_BOUTS_PER_BIRD, FIXTURE_SCENE_SPECIES

FOUR_BIRD_SCENE = "four_bird_real_audio"
SAME_BAND_PAIR_SCENE = "same_band_trill_pair"
COUNTERSINGING_SCENE = "countersinging_pair"
THREE_CALLER_SCENE = "three_caller_overlap"
SIX_CALLER_SCENE = "six_caller_chorus"
DEFAULT_SCENE_SEED = 0
SCENARIO_HASH_LENGTH = 12


@dataclass(frozen=True, slots=True)
class ChorusSceneTiming:
    # Silence before the first call (room for the trigger's noise floor to settle).
    lead_in_seconds: float = 1.5
    # Silence after the last call ends, so the last renders and solves land.
    tail_seconds: float = 6.0
    # The scheduled survey render is 30 s long; see the module docstring.
    minimum_scene_seconds: float = 32.0
    # Gap between one countersinging answer and the next.
    countersinging_gap_seconds: float = 0.5


@dataclass(frozen=True, slots=True)
class ChorusCaller:
    """One individual: a fixture clip (by short code, e.g. ``chsp``) sung from ``perch_m``."""

    individual_id: str
    clip_short_code: str
    perch_m: tuple[float, float, float]
    call_start_times_s: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ChorusScene:
    name: str
    description: str
    callers: tuple[ChorusCaller, ...]


def _perch(index: int) -> tuple[float, float, float]:
    return SPECIES_GATE_PERCHES_M[index]


def _staggered_bouts(
    clip_by_code: dict[str, FixtureBirdClip],
    codes_and_perches: Sequence[tuple[str, int]],
    *,
    stagger_seconds: float,
    bouts: int,
    bout_gap_seconds: float,
    timing: ChorusSceneTiming,
) -> tuple[ChorusCaller, ...]:
    """Callers entering ``stagger_seconds`` apart, so their calls overlap; each repeats ``bouts`` times."""
    longest_entry_end_s = max(
        index * stagger_seconds + clip_by_code[code].duration_s for index, (code, _) in enumerate(codes_and_perches)
    )
    bout_period_s = longest_entry_end_s + bout_gap_seconds
    callers = []
    for index, (code, perch_index) in enumerate(codes_and_perches):
        starts = tuple(
            round(timing.lead_in_seconds + bout * bout_period_s + index * stagger_seconds, 3) for bout in range(bouts)
        )
        callers.append(ChorusCaller(f"{code}-{index + 1}", code, _perch(perch_index), starts))
    return tuple(callers)


def _countersinging_callers(
    clip: FixtureBirdClip, perch_indices: tuple[int, int], answers_each: int, timing: ChorusSceneTiming
) -> tuple[ChorusCaller, ...]:
    period_s = clip.duration_s + timing.countersinging_gap_seconds
    starts: list[list[float]] = [[], []]
    for answer in range(2 * answers_each):
        starts[answer % 2].append(round(timing.lead_in_seconds + answer * period_s, 3))
    return tuple(
        ChorusCaller(f"{clip.short_code}-{index + 1}", clip.short_code, _perch(perch_index), tuple(starts[index]))
        for index, perch_index in enumerate(perch_indices)
    )


def chorus_scene_catalog(
    clips: Sequence[FixtureBirdClip] | None = None, timing: ChorusSceneTiming = ChorusSceneTiming()
) -> dict[str, ChorusScene]:
    """The overlapping-caller scenes (the four-bird scene is built by the S gate's builder)."""
    clip_by_code = {clip.short_code: clip for clip in (clips if clips is not None else load_fixture_bird_clips())}
    # Perch indices into SPECIES_GATE_PERCHES_M: 0 (6,6) and 1 (14,7) are 8 m apart;
    # 0 and 7 (18,16) are 15.6 m apart.
    scenes = (
        ChorusScene(
            SAME_BAND_PAIR_SCENE,
            "Chipping Sparrow + Dark-eyed Junco trills (same band), overlapping, 8 m apart, two bouts",
            _staggered_bouts(
                clip_by_code, (("chsp", 0), ("deju", 1)), stagger_seconds=1.0, bouts=2, bout_gap_seconds=2.0, timing=timing
            ),
        ),
        ChorusScene(
            COUNTERSINGING_SCENE,
            "Two Chipping Sparrows 15.6 m apart answering each other, three answers each",
            _countersinging_callers(clip_by_code["chsp"], (0, 7), answers_each=3, timing=timing),
        ),
        ChorusScene(
            THREE_CALLER_SCENE,
            "White-throated Sparrow, Blue Jay, American Crow entering 1.5 s apart, two bouts",
            _staggered_bouts(
                clip_by_code,
                (("wtsp", 0), ("blja", 1), ("amcr", 2)),
                stagger_seconds=1.5,
                bouts=2,
                bout_gap_seconds=2.0,
                timing=timing,
            ),
        ),
        ChorusScene(
            SIX_CALLER_SCENE,
            "Six species entering 0.8 s apart on six perches, two bouts",
            _staggered_bouts(
                clip_by_code,
                (("wtsp", 0), ("chsp", 1), ("deju", 2), ("blja", 3), ("amcr", 4), ("amro", 5)),
                stagger_seconds=0.8,
                bouts=2,
                bout_gap_seconds=2.0,
                timing=timing,
            ),
        ),
    )
    return {scene.name: scene for scene in scenes}


ALL_SCENES: tuple[str, ...] = (
    FOUR_BIRD_SCENE,
    SAME_BAND_PAIR_SCENE,
    COUNTERSINGING_SCENE,
    THREE_CALLER_SCENE,
    SIX_CALLER_SCENE,
)


def build_chorus_scenario(
    scene: ChorusScene,
    *,
    seed: int,
    clips: Sequence[FixtureBirdClip] | None = None,
    timing: ChorusSceneTiming = ChorusSceneTiming(),
) -> dict[str, Any]:
    """Simulator scenario dict for an overlapping-caller scene."""
    clip_by_code = {clip.short_code: clip for clip in (clips if clips is not None else load_fixture_bird_clips())}
    last_call_end_s = max(
        start_s + clip_by_code[caller.clip_short_code].duration_s
        for caller in scene.callers
        for start_s in caller.call_start_times_s
    )
    duration_s = max(last_call_end_s + timing.tail_seconds, timing.minimum_scene_seconds)
    scenario = _base_scenario(f"bird_chorus_{scene.name}_s{seed}", seed, duration_s)
    scenario["devices"] = [
        {"device_id": f"tetra-{chr(ord('a') + index)}", "kind": "sirith_tetra", "position_m": list(position)}
        for index, position in enumerate(SPECIES_GATE_NODE_POSITIONS_M)
    ]
    scenario["sources"] = [
        _bird_source(clip_by_code[caller.clip_short_code], caller.individual_id, caller.perch_m, list(caller.call_start_times_s))
        for caller in scene.callers
    ]
    return scenario


def build_four_bird_scenario(*, seed: int, clips: Sequence[FixtureBirdClip] | None = None) -> dict[str, Any]:
    """The S gate's real-audio fixture scene, unchanged, so Wave 1's bar is measured on the same audio."""
    clips_by_species = {clip.species: clip for clip in (clips if clips is not None else load_fixture_bird_clips())}
    return build_species_gate_scenario(
        [clips_by_species[name] for name in FIXTURE_SCENE_SPECIES], seed=seed, bouts_per_bird=FIXTURE_SCENE_BOUTS_PER_BIRD
    )


def build_scene_scenario(scene_name: str, *, seed: int = DEFAULT_SCENE_SEED) -> dict[str, Any]:
    clips = load_fixture_bird_clips()
    if scene_name == FOUR_BIRD_SCENE:
        return build_four_bird_scenario(seed=seed, clips=clips)
    catalog = chorus_scene_catalog(clips)
    if scene_name not in catalog:
        raise ValueError(f"unknown bird chorus scene {scene_name!r}; known: {', '.join(ALL_SCENES)}")
    return build_chorus_scenario(catalog[scene_name], seed=seed, clips=clips)


def render_scene_bundle(scene_name: str, bundle_directory: Path, *, seed: int = DEFAULT_SCENE_SEED) -> Path:
    """Render (or reuse) the scene's bundle. The file name carries a hash of the
    scenario TOML, so a changed scene never reuses a stale render."""
    scenario = build_scene_scenario(scene_name, seed=seed)
    scenario_hash = hashlib.sha256(scenario_to_toml(scenario).encode("utf-8")).hexdigest()[:SCENARIO_HASH_LENGTH]
    bundle_path = bundle_directory / f"{scene_name}-s{seed}-{scenario_hash}.zip"
    if not bundle_path.exists():
        render_scenario_bundle(scenario, bundle_path, sim_binary_path=locate_or_build_sim_binary())
    return bundle_path
