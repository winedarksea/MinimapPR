"""Render separation scenes with ``minimappr-sim --stems`` (cached by scenario hash) and load them.

Cache key = SHA-256 of the scenario TOML, every WAV clip it references, and the simulator binary,
so editing a scene, a clip or rebuilding the simulator re-renders; anything else reuses the zip.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from minimappr.sim.separation.oracle_reference_separators import SeparationSceneGroundTruth
from minimappr.sim.separation.separation_gate_config import (
    DEFAULT_SIM_BINARY_PATH,
    SIM_BINARY_ENVIRONMENT_VARIABLE,
)
from minimappr.sim.separation.separation_scene_catalog import SeparationSceneSpec
from minimappr.sim.separation.stem_bundle import StemBundle, load_stem_bundle

PCM16_FULL_SCALE = 32767.0
NANOSECONDS_PER_SECOND = 1e9
CACHE_KEY_HEX_LENGTH = 16
WAV_FILE_GENERATOR_KIND = "wav_file"


def resolve_sim_binary() -> Path:
    """``$MINIMAPPR_SIM_BINARY`` or the repo's release build; raises when neither exists."""
    binary = Path(os.environ.get(SIM_BINARY_ENVIRONMENT_VARIABLE, str(DEFAULT_SIM_BINARY_PATH)))
    if not binary.exists():
        raise FileNotFoundError(
            f"minimappr-sim binary not found at {binary}; run `cargo build --release -p minimappr-sim` "
            f"or set {SIM_BINARY_ENVIRONMENT_VARIABLE}"
        )
    return binary


def scenario_clip_paths(scenario_path: Path) -> list[Path]:
    """Every ``wav_file`` generator path in a scenario, resolved like the simulator does."""
    scenario = tomllib.loads(scenario_path.read_text(encoding="utf-8"))
    paths = []
    for source in scenario.get("sources", []):
        for call in source.get("calls", []):
            generator = call.get("generator", {})
            if generator.get("kind") == WAV_FILE_GENERATOR_KIND:
                paths.append((scenario_path.parent / generator["path"]).resolve())
    return paths


def scene_render_cache_key(scene: SeparationSceneSpec, sim_binary: Path) -> str:
    digest = hashlib.sha256()
    digest.update(scene.scenario_path.read_bytes())
    for clip_path in sorted(set(scenario_clip_paths(scene.scenario_path))):
        digest.update(clip_path.name.encode())
        digest.update(clip_path.read_bytes())
    digest.update(Path(sim_binary).read_bytes())
    return digest.hexdigest()[:CACHE_KEY_HEX_LENGTH]


def render_scene_bundle(
    scene: SeparationSceneSpec, cache_directory: Path, sim_binary: Path, render_timeout_seconds: float
) -> Path:
    """The scene's bundle zip (mixture + stems), rendering only on a cache miss."""
    cache_directory = Path(cache_directory)
    cache_directory.mkdir(parents=True, exist_ok=True)
    bundle_path = cache_directory / f"{scene.scene_id}-{scene_render_cache_key(scene, sim_binary)}.zip"
    if bundle_path.exists():
        return bundle_path
    partial_path = bundle_path.with_suffix(".partial.zip")
    completed = subprocess.run(
        [
            str(sim_binary), "render-bundle", "--scenario", str(scene.scenario_path),
            "--out", str(partial_path), "--stored", "--stems",
        ],
        capture_output=True,
        text=True,
        timeout=render_timeout_seconds,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"minimappr-sim failed to render {scene.scene_id} (exit {completed.returncode}): {completed.stderr.strip()}"
        )
    partial_path.replace(bundle_path)
    return bundle_path


@dataclass(frozen=True)
class RenderedSeparationScene:
    """A loaded scene: the node's recorded mixture plus what separators/scoring may know."""

    scene: SeparationSceneSpec
    bundle_path: Path
    mixture: np.ndarray
    ground_truth: SeparationSceneGroundTruth

    @property
    def stem_bundle(self) -> StemBundle:
        return self.ground_truth.stem_bundle


def _node_manifest_entry(bundle_manifest: dict, node_id: str) -> dict:
    for node in bundle_manifest["nodes"]:
        if node["node_id"] == node_id:
            return node
    raise KeyError(f"node {node_id!r} not in bundle manifest")


def _require_unrotated_node(node_entry: dict) -> None:
    """Sensor offsets are in the node frame; the scenes keep the node unrotated so they equal ENU."""
    orientation = node_entry.get("orientation") or {}
    rotated_axes = {axis: value for axis, value in orientation.items() if float(value) != 0.0}
    if rotated_axes:
        raise ValueError(f"node {node_entry['node_id']!r} is rotated {rotated_axes}; separation scenes must not be")


def load_rendered_scene(bundle_path: Path, scene: SeparationSceneSpec, reference_channel: int) -> RenderedSeparationScene:
    """Decode the node's PCM16 mixture and build its ``SeparationSceneGroundTruth``."""
    with zipfile.ZipFile(bundle_path) as archive:
        bundle_manifest = json.loads(archive.read("manifest.json"))
        node_entry = _node_manifest_entry(bundle_manifest, scene.node_id)
        sample_rate_hz, pcm = wavfile.read(io.BytesIO(archive.read(node_entry["audio_file"])))
    if pcm.dtype != np.int16:
        raise ValueError(f"{bundle_path}: mixture WAV is {pcm.dtype}, expected PCM16")
    _require_unrotated_node(node_entry)
    mixture = (np.atleast_2d(pcm.T).astype(np.float64)) / PCM16_FULL_SCALE
    stem_bundle = load_stem_bundle(bundle_path)
    if stem_bundle.sample_rate_hz != sample_rate_hz:
        raise ValueError(f"{bundle_path}: stems at {stem_bundle.sample_rate_hz} Hz, mixture at {sample_rate_hz} Hz")
    missing = set(scene.scored_source_ids) - set(stem_bundle.node_source_ids(scene.node_id))
    if missing:
        raise KeyError(f"{scene.scene_id}: scored sources without stems {sorted(missing)}")
    sensor_positions_m = np.asarray(node_entry["position_m"], dtype=np.float64) + np.asarray(
        node_entry["sensor_offsets_m"], dtype=np.float64
    )
    audio_start_session_seconds = (
        int(node_entry["audio_start_time_ns"]) - int(bundle_manifest["time_window"]["start_ns"])
    ) / NANOSECONDS_PER_SECOND
    ground_truth = SeparationSceneGroundTruth(
        stem_bundle=stem_bundle,
        node_id=scene.node_id,
        scored_source_ids=scene.scored_source_ids,
        reference_channel=reference_channel,
        sensor_positions_m=sensor_positions_m,
        speed_of_sound_mps=float(bundle_manifest["environment"]["speed_of_sound_mps"]),
        sample_rate_hz=int(sample_rate_hz),
        audio_start_session_seconds=audio_start_session_seconds,
    )
    return RenderedSeparationScene(scene=scene, bundle_path=Path(bundle_path), mixture=mixture, ground_truth=ground_truth)
