"""Classifier switch for replay benchmarks: real models vs the cheap stub.

``ClassifierMode.REAL`` runs the production ``localized_render`` routing
(YAMNet + BirdNET, drone head chain) on both backends:
- Rust sidecar: the default helper process ``python -m
  minimappr.sidecar_classifier_helper``, which inherits the app environment;
- Python direct ingest: the app's own ``_build_runtime_classifier``.
Model files are read from ``MINIMAPPR_USE_CASE_GATE_MODELS_DIR`` (default: the
main checkout's git-ignored ``data/models``, absent from worktrees). YAMNet is
a tracked asset and BirdNET 2.4 ships in the ``birdnet`` package; the drone
head and BirdNET V3 come from the models directory. The routing file is
pointed at a path that does not exist, so the code-default routing runs
rather than whatever stale ``data/classifier_routing.json`` a checkout holds.
``real_classifier_unavailable_reason()`` says why REAL cannot run (callers
skip, they do not fall back to the stub).

``ClassifierMode.STUB`` answers ``FAKE_CLASSIFIER_LABEL`` for every clip
(constant helper process for the sidecar, ``ConstantBirdClassifier`` as the
app's runtime classifier on both backends): the run measures admission,
localization and tracking, not labels.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from unittest import mock

from minimappr.classifiers.availability import backend_available
from minimappr.sim.replay_app_environment import ConstantBirdClassifier, write_fake_sidecar_classifier_helper

MODELS_DIRECTORY_ENVIRONMENT_VARIABLE = "MINIMAPPR_USE_CASE_GATE_MODELS_DIR"
DEFAULT_MODELS_DIRECTORY = Path(__file__).resolve().parents[2] / "data" / "models"
DRONE_HEAD_MODEL_FILE_NAME = "drone_head.onnx"
BIRDNET_V3_MODEL_RELATIVE_PATH = Path("birdnet_v3/BirdNET+_V3.0_Global_12K_FP16_pruned.onnx")
BIRDNET_V3_LABELS_RELATIVE_PATH = Path("birdnet_v3/BirdNET+_V3.0_Global_12K_Labels.csv")
ABSENT_ROUTING_FILE_NAME = "code_default_classifier_routing.json"
REAL_MODE_REQUIRED_BACKENDS = ("yamnet", "birdnet", "drone_head")
RUNTIME_CLASSIFIER_FACTORY_PATH = "minimappr.main._build_runtime_classifier"


class ClassifierMode(str, Enum):
    REAL = "real"
    STUB = "stub"


def models_directory() -> Path:
    return Path(os.environ.get(MODELS_DIRECTORY_ENVIRONMENT_VARIABLE, str(DEFAULT_MODELS_DIRECTORY)))


def real_classifier_unavailable_reason() -> str | None:
    """None when REAL mode can run here; otherwise what is missing."""
    directory = models_directory()
    if not directory.is_dir():
        return f"models directory {directory} is absent (set {MODELS_DIRECTORY_ENVIRONMENT_VARIABLE})"
    for model_file in (DRONE_HEAD_MODEL_FILE_NAME, BIRDNET_V3_MODEL_RELATIVE_PATH, BIRDNET_V3_LABELS_RELATIVE_PATH):
        if not (directory / model_file).is_file():
            return f"classifier file {directory / model_file} is absent"
    missing_backends = [name for name in REAL_MODE_REQUIRED_BACKENDS if not backend_available(name)]
    if missing_backends:
        return f"classifier backends not importable: {', '.join(missing_backends)}"
    return None


def classifier_mode_environment(
    mode: ClassifierMode, *, uses_sidecar: bool, work_directory: Path
) -> dict[str, str]:
    """Environment entries that select ``mode`` for the given backend."""
    if mode is ClassifierMode.STUB:
        if not uses_sidecar:
            return {}
        helper_path = write_fake_sidecar_classifier_helper(work_directory)
        return {"MINIMAPPR_SIDECAR_CLASSIFIER_COMMAND_JSON": json.dumps([sys.executable, str(helper_path)])}
    reason = real_classifier_unavailable_reason()
    if reason is not None:
        raise RuntimeError(f"real classifier mode is unavailable: {reason}")
    directory = models_directory()
    environment = {
        "MINIMAPPR_CLASSIFIER_ROUTING_CONFIG_PATH": str(work_directory / ABSENT_ROUTING_FILE_NAME),
        "MINIMAPPR_BIRDNET_ENABLED": "true",
        "MINIMAPPR_DRONE_HEAD_ENABLED": "true",
        "MINIMAPPR_DRONE_HEAD_MODEL_PATH": str(directory / DRONE_HEAD_MODEL_FILE_NAME),
        "MINIMAPPR_BIRDNET_V3_MODEL_PATH": str(directory / BIRDNET_V3_MODEL_RELATIVE_PATH),
        "MINIMAPPR_BIRDNET_V3_LABELS_PATH": str(directory / BIRDNET_V3_LABELS_RELATIVE_PATH),
        # Speech capture would pull a Hugging Face model and is not part of any gate.
        "MINIMAPPR_STT_ENABLED": "false",
    }
    if uses_sidecar:
        environment["MINIMAPPR_SIDECAR_CLASSIFIER_COMMAND_JSON"] = json.dumps(
            [sys.executable, "-m", "minimappr.sidecar_classifier_helper"]
        )
    return environment


@contextmanager
def app_runtime_classifier_patch(mode: ClassifierMode) -> Iterator[None]:
    """STUB replaces the app's own runtime classifier factory (direct ingest
    classifies with it; with the sidecar it only spares the model load); REAL leaves it."""
    if mode is ClassifierMode.REAL:
        yield
        return
    with mock.patch(RUNTIME_CLASSIFIER_FACTORY_PATH, lambda settings: ConstantBirdClassifier()):
        yield
