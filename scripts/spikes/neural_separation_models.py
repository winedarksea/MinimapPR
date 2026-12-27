#!/usr/bin/env python3
"""Neural separator worker for the M10 spike (runs in whichever env owns the framework).

Deliberately free of ``minimappr`` imports: Google's bird MixIT needs TensorFlow (present in the
``minimappr`` env) and the Asteroid Conv-TasNet needs PyTorch (installed only in a throwaway scratch
venv, never into the shared env). Loading both frameworks into one process risks duplicate
libomp/protobuf, so the orchestrator (``neural_separation_spike.py``) calls this file once per model
in a subprocess with the right interpreter.

    separate:    in.npz {key: float32 mono @ capture rate}  ->  out.npz {key: (n_outputs, n_samples)}
    export-onnx: convert the model, run it in ONNX Runtime, compare against the native framework.

Both sub-commands print one JSON line (timings / export outcome) on stdout's last line.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal as scipy_signal

# As minimappr/__init__.py does: ONNX Runtime, which tf2onnx loads too, reads it on import.
os.environ["ORT_DISABLE_TELEMETRY"] = os.environ.get("ORT_DISABLE_TELEMETRY", "").strip() or "1"


@dataclass(frozen=True)
class NeuralModelSpec:
    """One candidate. ``model_sample_rate_hz`` is the rate it was trained at (input is resampled
    to it and outputs back to the capture rate with a zero-phase polyphase filter, so outputs stay
    time-aligned with the reference mic). ``checkpoint_relative_path`` is under ``--models-dir``."""

    name: str
    framework: str
    model_sample_rate_hz: int
    output_count: int
    checkpoint_relative_path: str
    licence: str


MODEL_SPECS: dict[str, NeuralModelSpec] = {
    "bird_mixit_4": NeuralModelSpec(
        "bird_mixit_4", "tensorflow", 22050, 4, "mixit/output_sources4/model.ckpt-3223090",
        "Apache-2.0 (google-research/sound-separation bird_mixit checkpoint)",
    ),
    "bird_mixit_8": NeuralModelSpec(
        "bird_mixit_8", "tensorflow", 22050, 8, "mixit/output_sources8/model.ckpt-2178900",
        "Apache-2.0 (google-research/sound-separation bird_mixit checkpoint)",
    ),
    # The checkpoint's model_args say sample_rate 8000 (a stale asteroid default); the model card
    # and training set (Libri2Mix sep_clean 16k) are 16 kHz.
    "convtasnet_libri2mix_16k": NeuralModelSpec(
        "convtasnet_libri2mix_16k", "torch", 16000, 2, "convtasnet/ConvTasNet_Libri2Mix_sepclean_16k.bin",
        "CC-BY-SA-4.0 (HF JorisCos/ConvTasNet_Libri2Mix_sepclean_16k; LibriSpeech CC-BY-4.0)",
    ),
}

MIXIT_INPUT_TENSOR = "input_audio/receiver_audio:0"
MIXIT_OUTPUT_TENSOR = "denoised_waveforms:0"
MIXIT_META_GRAPH_FILE = "inference.meta"
ONNX_OPSET = 17
ONNX_VERIFICATION_SECONDS = 2.0
# Native-vs-ONNX agreement: SNR of the ONNX output against the framework output.
ONNX_AGREEMENT_MIN_SNR_DB = 40.0
# Found by sweeping lengths through the exported MixIT graph (44000, 44088, 44176, ... run).
ONNX_MIXIT_LENGTH_MULTIPLE = 88


def resample(audio: np.ndarray, from_rate_hz: int, to_rate_hz: int) -> np.ndarray:
    divisor = math.gcd(int(from_rate_hz), int(to_rate_hz))
    return scipy_signal.resample_poly(audio, to_rate_hz // divisor, from_rate_hz // divisor, axis=-1)


class MixitSeparator:
    """TF1 meta graph + checkpoint, CPU only (tensorflow-metal is hidden)."""

    def __init__(self, spec: NeuralModelSpec, models_directory: Path) -> None:
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")
        self._tf1 = tf.compat.v1
        self._tf1.disable_v2_behavior()
        checkpoint = models_directory / spec.checkpoint_relative_path
        self._graph = self._tf1.Graph()
        with self._graph.as_default():
            saver = self._tf1.train.import_meta_graph(str(checkpoint.parent / MIXIT_META_GRAPH_FILE))
            self._input = self._graph.get_tensor_by_name(MIXIT_INPUT_TENSOR)
            self._output = self._graph.get_tensor_by_name(MIXIT_OUTPUT_TENSOR)
            self._session = self._tf1.Session(graph=self._graph)
            saver.restore(self._session, str(checkpoint))

    def separate(self, mono: np.ndarray) -> np.ndarray:
        batch = np.asarray(mono, dtype=np.float32)[np.newaxis, np.newaxis, :]
        return self._session.run(self._output, {self._input: batch})[0]

    def export_onnx(self, onnx_path: Path) -> dict:
        import tf2onnx

        output_node = MIXIT_OUTPUT_TENSOR.split(":")[0]
        frozen = self._tf1.graph_util.convert_variables_to_constants(
            self._session, self._graph.as_graph_def(), [output_node]
        )
        model_proto, _ = tf2onnx.convert.from_graph_def(
            frozen, input_names=[MIXIT_INPUT_TENSOR], output_names=[MIXIT_OUTPUT_TENSOR],
            opset=ONNX_OPSET, output_path=str(onnx_path),
        )
        return {"onnx_ops": sorted({node.op_type for node in model_proto.graph.node})}

    def onnx_feed(self, mono: np.ndarray) -> dict[str, np.ndarray]:
        return {MIXIT_INPUT_TENSOR: np.asarray(mono, dtype=np.float32)[np.newaxis, np.newaxis, :]}


class ConvTasNetSeparator:
    """Asteroid Conv-TasNet (torch, CPU), loaded from the local checkpoint file."""

    def __init__(self, spec: NeuralModelSpec, models_directory: Path) -> None:
        import torch
        from asteroid.models import ConvTasNet

        torch.set_grad_enabled(False)
        self._torch = torch
        self._model = ConvTasNet.from_pretrained(str(models_directory / spec.checkpoint_relative_path)).eval()

    def separate(self, mono: np.ndarray) -> np.ndarray:
        tensor = self._torch.from_numpy(np.asarray(mono, dtype=np.float32))[None, :]
        return self._model(tensor)[0].numpy()

    def export_onnx(self, onnx_path: Path) -> dict:
        example = self._torch.zeros(1, 16000)
        self._torch.onnx.export(
            self._model, (example,), str(onnx_path), input_names=["mixture"], output_names=["sources"],
            dynamic_axes={"mixture": {1: "samples"}, "sources": {2: "samples"}}, opset_version=ONNX_OPSET,
        )
        import onnx

        return {"onnx_ops": sorted({node.op_type for node in onnx.load(str(onnx_path)).graph.node})}

    def onnx_feed(self, mono: np.ndarray) -> dict[str, np.ndarray]:
        return {"mixture": np.asarray(mono, dtype=np.float32)[np.newaxis, :]}


def load_separator(spec: NeuralModelSpec, models_directory: Path):
    if spec.framework == "tensorflow":
        return MixitSeparator(spec, models_directory)
    if spec.framework == "torch":
        return ConvTasNetSeparator(spec, models_directory)
    raise ValueError(f"unknown framework {spec.framework!r}")


def run_separation(spec: NeuralModelSpec, models_directory: Path, input_path: Path, output_path: Path, capture_rate_hz: int) -> dict:
    load_started = time.perf_counter()
    separator = load_separator(spec, models_directory)
    load_seconds = time.perf_counter() - load_started
    inputs = dict(np.load(input_path))
    outputs: dict[str, np.ndarray] = {}
    inference_seconds = 0.0
    audio_seconds = 0.0
    for key, mono in inputs.items():
        model_rate_audio = resample(np.asarray(mono, dtype=np.float64), capture_rate_hz, spec.model_sample_rate_hz)
        started = time.perf_counter()
        separated = separator.separate(model_rate_audio)
        inference_seconds += time.perf_counter() - started
        audio_seconds += model_rate_audio.shape[-1] / spec.model_sample_rate_hz
        restored = resample(np.asarray(separated, dtype=np.float64), spec.model_sample_rate_hz, capture_rate_hz)
        restored = restored[:, : mono.shape[-1]]
        if restored.shape[-1] < mono.shape[-1]:
            restored = np.pad(restored, ((0, 0), (0, mono.shape[-1] - restored.shape[-1])))
        outputs[key] = restored.astype(np.float32)
    np.savez(output_path, **outputs)
    return {
        "model": spec.name, "load_seconds": load_seconds, "inference_seconds": inference_seconds,
        "audio_seconds": audio_seconds, "real_time_factor": inference_seconds / max(audio_seconds, 1e-9),
        "clip_count": len(inputs),
    }


def run_onnx_export(spec: NeuralModelSpec, models_directory: Path, onnx_path: Path) -> dict:
    """Export, then check ONNX Runtime reproduces the framework output on a random clip."""
    outcome: dict = {"model": spec.name, "onnx_path": str(onnx_path), "exported": False, "onnxruntime_ok": False}
    separator = load_separator(spec, models_directory)
    try:
        outcome.update(separator.export_onnx(onnx_path))
        outcome["exported"] = True
        outcome["onnx_megabytes"] = onnx_path.stat().st_size / 1e6
    except Exception as export_error:  # noqa: BLE001 - the spike reports any exporter failure verbatim
        outcome["export_error"] = f"{type(export_error).__name__}: {str(export_error)[:600]}"
        return outcome
    import onnxruntime

    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    clip = np.random.default_rng(0).standard_normal(int(ONNX_VERIFICATION_SECONDS * spec.model_sample_rate_hz)) * 0.1
    # The MixIT graph only runs in ONNX Runtime when the length is a multiple of its frame step
    # (tf2onnx drops TF's dynamic pad-to-frame): check an arbitrary length, then a padded one.
    padded_length = int(math.ceil(clip.size / ONNX_MIXIT_LENGTH_MULTIPLE) * ONNX_MIXIT_LENGTH_MULTIPLE)
    for label, length in (("arbitrary_length", clip.size), ("padded_length", padded_length)):
        test_clip = np.pad(clip, (0, length - clip.size))
        try:
            native = np.asarray(separator.separate(test_clip), dtype=np.float64)
            onnx_output = np.asarray(session.run(None, separator.onnx_feed(test_clip))[0], dtype=np.float64)[0]
            error = onnx_output - native
            agreement_db = 10.0 * math.log10(float(np.sum(native**2)) / max(float(np.sum(error**2)), 1e-30))
            outcome[f"{label}_samples"] = length
            outcome[f"{label}_native_vs_onnx_snr_db"] = agreement_db
            outcome[f"{label}_ok"] = agreement_db >= ONNX_AGREEMENT_MIN_SNR_DB
        except Exception as runtime_error:  # noqa: BLE001
            outcome[f"{label}_ok"] = False
            outcome[f"{label}_error"] = f"{type(runtime_error).__name__}: {str(runtime_error)[-300:]}"
    outcome["onnxruntime_ok"] = bool(outcome.get("arbitrary_length_ok") or outcome.get("padded_length_ok"))
    return outcome


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("separate", "export-onnx"))
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS))
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-rate-hz", type=int, default=48000)
    arguments = parser.parse_args()
    spec = MODEL_SPECS[arguments.model]
    if arguments.command == "separate":
        result = run_separation(spec, arguments.models_dir, arguments.input, arguments.output, arguments.capture_rate_hz)
    else:
        result = run_onnx_export(spec, arguments.models_dir, arguments.output)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
