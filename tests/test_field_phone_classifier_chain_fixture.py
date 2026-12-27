"""Shared classifier-chain fixture, checked against the Python implementations.

``minimappr-core/src/classifier_chain`` checks the same files from Rust, so
the phone's chain schema, frame vote and YAMNet input gain cannot drift from
the server's routing.py / DroneHeadClassifier / apply_bounded_rms_gain.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from minimappr.audio_processing.levels import apply_bounded_rms_gain
from minimappr.audio_processing.profiles import load_audio_processing_configuration
from minimappr.classifiers.drone_head import DroneHeadClassifier
from minimappr.classifiers.routing import (
    CONTEXT_FIELD_PHONE,
    FIELD_PHONE_BACKENDS,
    FIELD_PHONE_BIRDNET_MIN_CONFIDENCE,
    default_routing,
    parse_routing_document,
    routing_to_dict,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPOSITORY_ROOT / "tests" / "fixtures" / "classifier_chain"
YAMNET_EMBEDDING_WIDTH = 1024


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def _fake_onnxruntime(frame_rows: list[list[float]]) -> types.ModuleType:
    """onnxruntime stand-in: the frame's first embedding value indexes its row,
    so DroneHeadClassifier's real constructor and clip decision both run."""

    class _FakeInput:
        name = "embedding"

    class _FakeSession:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _output_names, feeds):
            frame_index = int(feeds["embedding"][0, 0])
            return [np.asarray([frame_rows[frame_index]], dtype=np.float32)]

    class _FakeSessionOptions:
        intra_op_num_threads = 0

    module = types.ModuleType("onnxruntime")
    module.InferenceSession = _FakeSession
    module.SessionOptions = _FakeSessionOptions
    module.disable_telemetry_events = lambda: None
    return module


def run_drone_head_clip_decision(
    labels: list[str],
    negative_label: str | None,
    config: dict,
    frame_probabilities: list[list[float]],
) -> dict:
    """Clip decision from the real DroneHeadClassifier on given softmax rows."""
    with tempfile.TemporaryDirectory() as directory:
        model_path = Path(directory) / "drone_head.onnx"
        model_path.write_bytes(b"")
        metadata: dict = {"labels": labels}
        if negative_label is not None:
            metadata["negative_label"] = negative_label
        (Path(directory) / "drone_head.metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        with mock.patch.dict(sys.modules, {"onnxruntime": _fake_onnxruntime(frame_probabilities)}):
            classifier = DroneHeadClassifier(model_path, **config)
        frames = np.zeros((len(frame_probabilities), YAMNET_EMBEDDING_WIDTH), dtype=np.float32)
        frames[:, 0] = np.arange(len(frame_probabilities))
        result = classifier.classify_embedding(frames)
    positive_names = [name for name in labels if name.lower() != classifier._negative_label]
    return {
        "expected_label": result.label,
        "expected_confidence": result.confidence,
        "expected_frame_fractions": {
            name: result.features[f"{name}_frame_fraction"] for name in positive_names
        },
    }


# ------------------------------------------------------------------ chain


def test_field_phone_chain_fixture_is_valid_routing_and_matches_server_defaults() -> None:
    chain = _load_fixture("field_phone_chain_v1.json")
    parsed = parse_routing_document(copy.deepcopy(chain), source="field_phone_chain_v1.json")
    server = default_routing()

    assert set(parsed.contexts) == {CONTEXT_FIELD_PHONE}
    assert parsed.contexts[CONTEXT_FIELD_PHONE] == server.contexts[CONTEXT_FIELD_PHONE]
    # Phone members carry the server's specs; only the server-side model path
    # and the server-only similarity embedding differ.
    server_document = routing_to_dict(server)
    for member_id, spec in chain["classifiers"].items():
        expected = dict(server_document["classifiers"][member_id])
        expected.pop("model_path", None)
        expected.pop("compact_embedding", None)
        assert spec == expected
        assert spec["backend"] in FIELD_PHONE_BACKENDS
    assert chain["chains"] == [c for c in server_document["chains"] if c["id"] in chain["classifiers"]]


def test_field_phone_birdnet_threshold_differs_from_server_member() -> None:
    routing = default_routing()
    field_phone = routing.contexts[CONTEXT_FIELD_PHONE]
    assert field_phone.member_min_confidence["birdnet"] == FIELD_PHONE_BIRDNET_MIN_CONFIDENCE == 0.25
    assert routing.classifiers["birdnet"].min_confidence == 0.40
    assert field_phone.disabled_members == ("yamnet", "drone_head")


def test_routing_validation_cases_match_python_parser() -> None:
    vectors = _load_fixture("classifier_chain_decision_vectors_v1.json")
    for case in vectors["routing_validation_cases"]:
        try:
            parse_routing_document(copy.deepcopy(case["document"]), source=case["name"])
            accepted = True
        except ValueError:
            accepted = False
        assert accepted == case["accepted"], case["name"]


def test_session_label_ids_keep_birdnet_rows_unchanged() -> None:
    vectors = _load_fixture("classifier_chain_decision_vectors_v1.json")
    assert vectors["classifier_model_ids"] == {"birdnet": 3, "yamnet": 4, "drone_head": 5}
    for case in vectors["session_label_ids"]:
        if case["classifier_model_id"] == vectors["classifier_model_ids"]["birdnet"]:
            assert case["label_id"] == case["row"]


# ------------------------------------------------------------- frame vote


@pytest.mark.parametrize(
    "case",
    _load_fixture("classifier_chain_decision_vectors_v1.json")["embedding_head_frame_vote_cases"],
    ids=lambda case: case["name"],
)
def test_embedding_head_frame_vote_vectors_match_drone_head_classifier(case: dict) -> None:
    actual = run_drone_head_clip_decision(
        case["labels"], case["negative_label"], case["config"], case["frame_probabilities"]
    )
    assert actual["expected_label"] == case["expected_label"]
    assert actual["expected_confidence"] == pytest.approx(case["expected_confidence"], abs=1e-9)
    assert actual["expected_frame_fractions"] == pytest.approx(case["expected_frame_fractions"], abs=1e-12)


# --------------------------------------------------------------- rms gain


def test_yamnet_gain_profile_matches_server_audio_processing_profile() -> None:
    profile = _load_fixture("classifier_chain_decision_vectors_v1.json")["yamnet_bounded_rms_gain_profile"]
    server_profile = load_audio_processing_configuration(
        REPOSITORY_ROOT / "data" / "audio_processing.json"
    ).profile(profile["profile_name"])
    bounded = next(stage for stage in server_profile.stages if stage["type"] == "bounded_rms_gain")
    assert profile["mean_center"] == any(stage["type"] == "mean_center" for stage in server_profile.stages)
    for key in ("target_rms_dbfs", "max_gain_db", "peak_ceiling_dbfs", "boost_only"):
        assert profile[key] == bounded[key], key


def test_yamnet_bounded_rms_gain_vectors_match_levels_module() -> None:
    vectors = _load_fixture("classifier_chain_decision_vectors_v1.json")
    profile = vectors["yamnet_bounded_rms_gain_profile"]
    for case in vectors["yamnet_bounded_rms_gain_cases"]:
        output, report = apply_bounded_rms_gain(
            np.asarray(case["input"], dtype=np.float32),
            target_rms=10.0 ** (profile["target_rms_dbfs"] / 20.0),
            max_gain=10.0 ** (profile["max_gain_db"] / 20.0),
            peak_ceiling=10.0 ** (profile["peak_ceiling_dbfs"] / 20.0),
            center=profile["mean_center"],
            boost_only=profile["boost_only"],
        )
        assert report.applied_gain_db == pytest.approx(case["expected_applied_gain_db"], abs=1e-9), case["name"]
        np.testing.assert_allclose(output, case["expected_output"], rtol=0, atol=1e-7, err_msg=case["name"])
