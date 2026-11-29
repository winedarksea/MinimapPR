"""Shared fixtures for the R15 recording qualification suite (plan acceptance 1-6).

Each scene is rendered by the simulator once per test session, replayed through one recording
session, downloaded once, and (on demand) re-rendered from its raw store with ground truth or
with zero objects; every test then scores those shared outputs.

Set ``MINIMAPPR_QUALIFICATION_MEASUREMENTS_JSON=<path>`` to write every measured number to JSON
(the acceptance report is built from it). Skips when the simulator binary is unavailable.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from minimappr.object_render.types import RecordingRenderResult
from tests.qualification.qualification_session_support import (
    DownloadedExports,
    QualificationScene,
    ReplayedSession,
    download_recording_exports,
    ground_truth_source_trajectories,
    load_qualification_scene,
    replay_scene_through_recording_session,
    rerender_from_raw,
)

MEASUREMENTS_ENVIRONMENT_VARIABLE = "MINIMAPPR_QUALIFICATION_MEASUREMENTS_JSON"


@dataclass
class QualifiedRun:
    scene: QualificationScene
    session: ReplayedSession
    downloads: DownloadedExports
    workspace: Path
    rerenders: dict[str, tuple[RecordingRenderResult, Path]] = field(default_factory=dict)

    def ground_truth_rerender(self) -> tuple[RecordingRenderResult, Path]:
        return self._rerender("ground_truth", ground_truth_source_trajectories(self.scene))

    def zero_object_rerender(self) -> tuple[RecordingRenderResult, Path]:
        return self._rerender("zero_objects", [])

    def _rerender(self, name: str, trajectories) -> tuple[RecordingRenderResult, Path]:
        if name not in self.rerenders:
            self.rerenders[name] = rerender_from_raw(
                self.scene, self.session, self.workspace / f"rerender_{name}", trajectories=trajectories
            )
        return self.rerenders[name]


class QualificationRuns:
    def __init__(self, root: Path, sim_binary: Path) -> None:
        self._root = root
        self._sim_binary = sim_binary
        self._runs: dict[tuple, QualifiedRun] = {}

    def get(self, scene_id: str, *, yaw_deg: float = 0.0, lone_source_id: str | None = None) -> QualifiedRun:
        key = (scene_id, yaw_deg, lone_source_id)
        if key not in self._runs:
            scene = load_qualification_scene(
                scene_id, self._root / "sim_cache", self._sim_binary, yaw_deg=yaw_deg, lone_source_id=lone_source_id
            )
            workspace = self._root / f"run_{len(self._runs)}"
            session = replay_scene_through_recording_session(scene, workspace / "session")
            assert session.state == "completed", (scene.scene_id, session.error, session.render_errors)
            downloads = download_recording_exports(session, workspace / "downloads")
            self._runs[key] = QualifiedRun(scene, session, downloads, workspace)
        return self._runs[key]


@pytest.fixture(scope="session")
def qualification_runs(tmp_path_factory) -> QualificationRuns:
    from minimappr.sim.separation.separation_scene_rendering import resolve_sim_binary

    try:
        sim_binary = resolve_sim_binary()
    except FileNotFoundError as missing:
        pytest.skip(f"recording qualification SKIPPED: {missing}")
    return QualificationRuns(tmp_path_factory.mktemp("recording_qualification"), sim_binary)


@pytest.fixture(scope="session")
def qualification_measurements():
    """Nested dict of measured numbers; written to JSON at session end when requested."""
    measurements: dict = {}
    yield measurements
    destination = os.environ.get(MEASUREMENTS_ENVIRONMENT_VARIABLE)
    if destination:
        Path(destination).write_text(json.dumps(measurements, indent=2, sort_keys=True, default=str))
