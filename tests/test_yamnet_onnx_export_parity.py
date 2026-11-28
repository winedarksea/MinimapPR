"""Parity of the field-app YAMNet ONNX export against the server's SavedModel.

Runs ``scripts/export_yamnet_onnx.py`` once per session, then feeds identical
server-conditioned 16 kHz waveforms (``resample_poly`` + bounded RMS gain, the
exact ``YAMNetClassifier.classify`` path) to the TensorFlow SavedModel and to the
ONNX graph on onnxruntime's CPU provider. Checks per-patch scores, embeddings and
log-mel within float tolerances, identical top-1 class, and identical drone-head
decisions when the head reads embeddings from either backend.

Skips cleanly when TensorFlow / tf2onnx / onnx / onnxruntime or the bundled
SavedModel are unavailable, so the main suite stays green on light machines.

Set ``MINIMAPPR_DRONE_PARITY_WAV_DIR`` to a directory of real drone/ambient WAVs
(e.g. the ``drone_dataset/wav`` layout from ``scripts/fetch_drone_audio.py``) to
extend the drone-head decision check to a deterministic sample of them; those
clips are not committed because their licence is not recorded in the repo.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
pytest.importorskip("tf2onnx")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from scipy.signal import resample_poly  # noqa: E402

from minimappr.classifiers.drone_head import DroneHeadClassifier  # noqa: E402
from minimappr.classifiers.yamnet import prepare_waveform_for_yamnet  # noqa: E402
from minimappr.classifiers.yamnet_model import (  # noqa: E402
    validate_yamnet_model_asset,
    yamnet_model_asset_directory,
)
from tests.field_audio_fixtures import field_audio_clips, load_field_audio_clip  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPORT_SCRIPT_PATH = REPOSITORY_ROOT / "scripts" / "export_yamnet_onnx.py"
DRONE_PARITY_WAV_DIRECTORY_ENV = "MINIMAPPR_DRONE_PARITY_WAV_DIR"
DRONE_PARITY_SAMPLE_CLIPS_PER_SUBDIRECTORY = 12

YAMNET_SAMPLE_RATE_HZ = 16000
# Tolerances: observed max abs differences (Apple M2 CPU, committed clips plus 32
# real drone/ambient/coyote clips) are 2.5e-5 scores, 4.5e-5 embeddings and
# 7.4e-4 log-mel (natural-log units; largest on near-floor bins) — float32
# reassociation in the DFT-as-MatMul and conv kernels. Bounds keep >=2x headroom.
SCORE_ABSOLUTE_TOLERANCE = 1e-4
EMBEDDING_ABSOLUTE_TOLERANCE = 2e-4
LOG_MEL_ABSOLUTE_TOLERANCE = 2e-3
DRONE_HEAD_CONFIDENCE_ABSOLUTE_TOLERANCE = 1e-3

# Synthetic quadrotor-like clip: four slightly detuned blade-pass fundamentals
# with harmonic series plus broadband noise. No drone audio is committed (licence
# unrecorded); with the current head this clip lands a borderline "drone"
# decision (clip mean ~0.69), which is exactly where backend drift would flip it.
SYNTHETIC_ROTOR_DURATION_SECONDS = 3.0
SYNTHETIC_ROTOR_FUNDAMENTALS_HZ = (150.0, 157.0, 163.0, 171.0)
SYNTHETIC_ROTOR_HARMONIC_COUNT = 30
SYNTHETIC_ROTOR_HARMONIC_ROLLOFF_EXPONENT = 0.7
SYNTHETIC_ROTOR_RELATIVE_NOISE_STANDARD_DEVIATION = 0.02
SYNTHETIC_ROTOR_PEAK_AMPLITUDE = 0.3
SYNTHETIC_RANDOM_SEED = 20261128
# YAMNet's minimum patch (0.975 s) and a window that is not a hop multiple.
EDGE_CASE_WAVEFORM_SAMPLE_COUNTS = (15600, 16000, 24321)


def _load_export_script_module():
    spec = importlib.util.spec_from_file_location("export_yamnet_onnx", EXPORT_SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: dataclasses resolve their module via sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _force_tensorflow_onto_cpu() -> None:
    # The server reference runs on CPU; a Metal/CUDA device would add its own
    # kernel error to the comparison. Device lists freeze once TF initializes,
    # so this only applies when nothing earlier in the session touched TF.
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass


@pytest.fixture(scope="module")
def export_script():
    return _load_export_script_module()


@pytest.fixture(scope="module")
def exported_models_directory(tmp_path_factory, export_script) -> Path:
    try:
        validate_yamnet_model_asset()
    except RuntimeError as error:
        pytest.skip(f"Bundled YAMNet SavedModel unavailable: {error}")
    output_directory = tmp_path_factory.mktemp("field_app_models")
    export_script.export_field_app_models(output_directory)
    return output_directory


@pytest.fixture(scope="module")
def tensorflow_yamnet():
    _force_tensorflow_onto_cpu()
    return tf.saved_model.load(str(yamnet_model_asset_directory()))


@pytest.fixture(scope="module")
def onnx_yamnet_session(exported_models_directory, export_script):
    model_path = exported_models_directory / export_script.YAMNET_ONNX_FILE_NAME
    return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])


@pytest.fixture(scope="module")
def drone_head(exported_models_directory, export_script) -> DroneHeadClassifier:
    return DroneHeadClassifier(exported_models_directory / export_script.DRONE_HEAD_ONNX_FILE_NAME)


def _server_conditioned_waveform(samples: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    """Mirror ``YAMNetClassifier.classify`` preprocessing (resample, then gain)."""
    waveform = samples.astype(np.float32)
    if sample_rate_hz != YAMNET_SAMPLE_RATE_HZ:
        waveform = resample_poly(waveform, up=YAMNET_SAMPLE_RATE_HZ, down=sample_rate_hz).astype(np.float32)
    return prepare_waveform_for_yamnet(waveform)


def _synthetic_rotor_clip() -> tuple[np.ndarray, int]:
    sample_rate_hz = YAMNET_SAMPLE_RATE_HZ
    nyquist_hz = sample_rate_hz / 2.0
    random_generator = np.random.default_rng(SYNTHETIC_RANDOM_SEED)
    time_seconds = np.arange(int(SYNTHETIC_ROTOR_DURATION_SECONDS * sample_rate_hz)) / sample_rate_hz
    waveform = np.zeros_like(time_seconds)
    for fundamental_hz in SYNTHETIC_ROTOR_FUNDAMENTALS_HZ:
        for harmonic_number in range(1, SYNTHETIC_ROTOR_HARMONIC_COUNT + 1):
            if fundamental_hz * harmonic_number >= nyquist_hz:
                break
            phase_radians = random_generator.uniform(0.0, 2.0 * np.pi)
            waveform += np.sin(2.0 * np.pi * fundamental_hz * harmonic_number * time_seconds + phase_radians) / (
                harmonic_number**SYNTHETIC_ROTOR_HARMONIC_ROLLOFF_EXPONENT
            )
    waveform /= np.max(np.abs(waveform))
    waveform += random_generator.normal(0.0, SYNTHETIC_ROTOR_RELATIVE_NOISE_STANDARD_DEVIATION, time_seconds.size)
    waveform *= SYNTHETIC_ROTOR_PEAK_AMPLITUDE / np.max(np.abs(waveform))
    return waveform.astype(np.float32), sample_rate_hz


def _committed_parity_waveforms() -> dict[str, np.ndarray]:
    waveforms = {
        clip.file: _server_conditioned_waveform(*load_field_audio_clip(clip)) for clip in field_audio_clips()
    }
    waveforms["synthetic_rotor"] = _server_conditioned_waveform(*_synthetic_rotor_clip())
    return waveforms


def _optional_real_drone_waveforms() -> dict[str, np.ndarray]:
    configured_directory = os.environ.get(DRONE_PARITY_WAV_DIRECTORY_ENV, "").strip()
    if not configured_directory:
        return {}
    import soundfile as sf  # noqa: PLC0415

    waveforms: dict[str, np.ndarray] = {}
    for subdirectory in sorted(p for p in Path(configured_directory).iterdir() if p.is_dir()):
        for wav_path in sorted(subdirectory.glob("*.wav"))[:DRONE_PARITY_SAMPLE_CLIPS_PER_SUBDIRECTORY]:
            samples, sample_rate_hz = sf.read(str(wav_path), dtype="float32", always_2d=True)
            waveforms[f"{subdirectory.name}/{wav_path.name}"] = _server_conditioned_waveform(
                samples.mean(axis=1), int(sample_rate_hz)
            )
    return waveforms


@pytest.fixture(scope="module")
def backend_outputs_by_clip(tensorflow_yamnet, onnx_yamnet_session):
    """clip name -> (tensorflow outputs, onnx outputs), each (scores, embeddings, log_mel)."""
    outputs = {}
    for clip_name, waveform in {**_committed_parity_waveforms(), **_optional_real_drone_waveforms()}.items():
        tensorflow_outputs = tuple(tensor.numpy() for tensor in tensorflow_yamnet(waveform))
        onnx_outputs = tuple(onnx_yamnet_session.run(None, {"waveform": waveform}))
        outputs[clip_name] = (tensorflow_outputs, onnx_outputs)
    return outputs


def test_export_declares_waveform_input_and_three_named_outputs(exported_models_directory, export_script):
    model = onnx.load(str(exported_models_directory / export_script.YAMNET_ONNX_FILE_NAME))
    assert [i.name for i in model.graph.input] == ["waveform"]
    assert [o.name for o in model.graph.output] == ["scores", "embeddings", "log_mel_spectrogram"]


def test_export_uses_only_default_domain_onnx_ops_at_opset_17(exported_models_directory, export_script):
    model = onnx.load(str(exported_models_directory / export_script.YAMNET_ONNX_FILE_NAME))
    assert {node.domain for node in model.graph.node} <= {""}
    assert {(o.domain, o.version) for o in model.opset_import} == {("", export_script.YAMNET_ONNX_OPSET)}
    # No contrib/custom or TF-only ops slipped through (e.g. an unconverted RFFT).
    assert "DFT" not in {node.op_type for node in model.graph.node}


def test_manifest_hashes_match_written_files(exported_models_directory, export_script):
    import json

    manifest = json.loads((exported_models_directory / export_script.MODELS_MANIFEST_FILE_NAME).read_text())
    for entry in manifest["files"]:
        written_path = exported_models_directory / entry["file_name"]
        assert written_path.stat().st_size == entry["size_bytes"]
        assert export_script.file_sha256_hex(written_path) == entry["sha256"]


@pytest.mark.parametrize("sample_count", EDGE_CASE_WAVEFORM_SAMPLE_COUNTS)
def test_patch_framing_matches_for_edge_window_lengths(tensorflow_yamnet, onnx_yamnet_session, sample_count):
    waveform = np.random.default_rng(sample_count).normal(0.0, 0.1, sample_count).astype(np.float32)
    tensorflow_scores, tensorflow_embeddings, _ = (t.numpy() for t in tensorflow_yamnet(waveform))
    onnx_scores, onnx_embeddings, _ = onnx_yamnet_session.run(None, {"waveform": waveform})
    assert onnx_scores.shape == tensorflow_scores.shape
    np.testing.assert_allclose(onnx_embeddings, tensorflow_embeddings, atol=EMBEDDING_ABSOLUTE_TOLERANCE, rtol=0)


def test_scores_embeddings_and_log_mel_match_saved_model(backend_outputs_by_clip):
    for clip_name, (tensorflow_outputs, onnx_outputs) in backend_outputs_by_clip.items():
        tensorflow_scores, tensorflow_embeddings, tensorflow_log_mel = tensorflow_outputs
        onnx_scores, onnx_embeddings, onnx_log_mel = onnx_outputs
        assert onnx_scores.shape == tensorflow_scores.shape, clip_name
        np.testing.assert_allclose(onnx_scores, tensorflow_scores, atol=SCORE_ABSOLUTE_TOLERANCE, rtol=0, err_msg=clip_name)
        np.testing.assert_allclose(
            onnx_embeddings, tensorflow_embeddings, atol=EMBEDDING_ABSOLUTE_TOLERANCE, rtol=0, err_msg=clip_name
        )
        np.testing.assert_allclose(
            onnx_log_mel, tensorflow_log_mel, atol=LOG_MEL_ABSOLUTE_TOLERANCE, rtol=0, err_msg=clip_name
        )


def test_clip_top_class_matches_saved_model(backend_outputs_by_clip):
    for clip_name, (tensorflow_outputs, onnx_outputs) in backend_outputs_by_clip.items():
        tensorflow_top_class = int(np.argmax(tensorflow_outputs[0].mean(axis=0)))
        onnx_top_class = int(np.argmax(onnx_outputs[0].mean(axis=0)))
        assert onnx_top_class == tensorflow_top_class, clip_name


def test_drone_head_decisions_identical_on_either_backend_embeddings(backend_outputs_by_clip, drone_head):
    for clip_name, (tensorflow_outputs, onnx_outputs) in backend_outputs_by_clip.items():
        from_tensorflow = drone_head.classify_embedding(tensorflow_outputs[1])
        from_onnx = drone_head.classify_embedding(onnx_outputs[1])
        assert from_onnx.label == from_tensorflow.label, clip_name
        assert from_onnx.confidence == pytest.approx(
            from_tensorflow.confidence, abs=DRONE_HEAD_CONFIDENCE_ABSOLUTE_TOLERANCE
        ), clip_name
