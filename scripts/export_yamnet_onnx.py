#!/usr/bin/env python3
"""Export the bundled YAMNet SavedModel to ONNX for the field app (ONNX Runtime Android).

The exported graph keeps YAMNet's in-graph front end (framing, STFT as a DFT
matmul, mel filterbank, log offset, 0.96 s patch framing), so the phone feeds
16 kHz mono float32 waveform and gets the same three outputs as the server's
SavedModel call:

- ``scores``               [N, 521]  per-patch class scores (sigmoid)
- ``embeddings``           [N, 1024] per-patch embeddings (drone-head input)
- ``log_mel_spectrogram``  [M, 64]   front-end output, for diagnostics

The server's bounded RMS gain (``prepare_waveform_for_yamnet``) is deliberately
NOT in the graph: the phone applies it from the shared classifier-chain config,
so changing gain never requires re-exporting the model.

The drone head (``data/models/drone_head.onnx``) is already int8 ONNX; it is
copied next to the YAMNet export with its metadata so both bundled assets come
from one command. ``models_manifest.json`` records byte sizes, SHA-256, opset and
op lists for the app's model manifest.

The default output directory is gitignored (``field-app/build/models``); copy
the files into the APK assets from there (see
docs/field_mode_progress/app_usable_m2.md).

Usage::

    python scripts/export_yamnet_onnx.py
    python scripts/export_yamnet_onnx.py --output-dir /some/dir
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

import minimappr  # noqa: E402, F401 - turns ONNX Runtime telemetry off, also for the tf2onnx child process

logger = logging.getLogger("export_yamnet_onnx")

YAMNET_SAVED_MODEL_DIRECTORY = REPOSITORY_ROOT / "minimappr" / "assets" / "yamnet"
DRONE_HEAD_MODEL_PATH = REPOSITORY_ROOT / "data" / "models" / "drone_head.onnx"
DRONE_HEAD_METADATA_PATH = REPOSITORY_ROOT / "data" / "models" / "drone_head.metadata.json"
DEFAULT_OUTPUT_DIRECTORY = REPOSITORY_ROOT / "field-app" / "build" / "models"

YAMNET_ONNX_FILE_NAME = "yamnet.onnx"
DRONE_HEAD_ONNX_FILE_NAME = "drone_head.onnx"
DRONE_HEAD_METADATA_FILE_NAME = "drone_head.metadata.json"
MODELS_MANIFEST_FILE_NAME = "models_manifest.json"

# Opset 17 is the newest tf2onnx 1.17 emits with full coverage and is well
# inside what onnxruntime-android 1.31 supports.
YAMNET_ONNX_OPSET = 17
YAMNET_SAVED_MODEL_SIGNATURE = "serving_default"
YAMNET_INPUT_NAME = "waveform"
YAMNET_SAMPLE_RATE_HZ = 16000
YAMNET_SCORE_CLASS_COUNT = 521
YAMNET_EMBEDDING_DIMENSION = 1024
YAMNET_LOG_MEL_BIN_COUNT = 64
# SavedModel signature output name -> descriptive ONNX output name.
YAMNET_OUTPUT_RENAMES = {
    "output_0": "scores",
    "output_1": "embeddings",
    "output_2": "log_mel_spectrogram",
}
DEFAULT_ONNX_DOMAINS = frozenset({"", "ai.onnx"})
FILE_HASH_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class ExportedModelRecord:
    file_name: str
    size_bytes: int
    sha256_hex: str
    opset: int
    operator_types: tuple[str, ...]
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]


def file_sha256_hex(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(FILE_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def run_tf2onnx_conversion(saved_model_directory: Path, raw_output_path: Path) -> None:
    """Run the tf2onnx CLI in a child process.

    A child keeps TensorFlow's global graph/device state out of the caller (the
    parity test also loads the SavedModel eagerly in-process).
    """
    command = [
        sys.executable,
        "-m",
        "tf2onnx.convert",
        "--saved-model",
        str(saved_model_directory),
        "--tag",
        "serve",
        "--signature_def",
        YAMNET_SAVED_MODEL_SIGNATURE,
        "--opset",
        str(YAMNET_ONNX_OPSET),
        "--output",
        str(raw_output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0 or not raw_output_path.is_file():
        raise RuntimeError(
            "tf2onnx conversion failed (exit "
            f"{completed.returncode}):\n{completed.stderr[-4000:]}"
        )


def rename_graph_outputs(model, output_renames: dict[str, str]) -> None:
    graph = model.graph
    present_output_names = {output.name for output in graph.output}
    missing_output_names = set(output_renames) - present_output_names
    if missing_output_names:
        raise RuntimeError(
            f"tf2onnx output names changed; missing {sorted(missing_output_names)}, "
            f"found {sorted(present_output_names)}"
        )
    for node in graph.node:
        for index, name in enumerate(node.output):
            if name in output_renames:
                node.output[index] = output_renames[name]
        for index, name in enumerate(node.input):
            if name in output_renames:
                node.input[index] = output_renames[name]
    for output in graph.output:
        output.name = output_renames[output.name]


def canonicalize_tensor_and_node_names(model) -> None:
    """Rename intermediate tensors/nodes by graph position so exports are byte-reproducible.

    tf2onnx names folded constants and nodes from run-dependent counters (a
    fixed PYTHONHASHSEED does not help), so two exports of the same SavedModel
    differ only in names. Positional names make the SHA-256 in the app's model
    manifest reproducible from this script. Graph inputs/outputs keep their names.
    """
    graph = model.graph
    preserved_names = {i.name for i in graph.input} | {o.name for o in graph.output}
    canonical_names: dict[str, str] = {}

    def canonical_name(original_name: str) -> str:
        if not original_name or original_name in preserved_names:
            return original_name
        if original_name not in canonical_names:
            canonical_names[original_name] = f"tensor_{len(canonical_names)}"
        return canonical_names[original_name]

    for node_index, node in enumerate(graph.node):
        for position, name in enumerate(node.input):
            node.input[position] = canonical_name(name)
        for position, name in enumerate(node.output):
            node.output[position] = canonical_name(name)
        node.name = f"{node.op_type}_{node_index}"
    unreferenced_initializers = [i.name for i in graph.initializer if i.name not in canonical_names]
    if unreferenced_initializers:
        raise RuntimeError(f"Exported graph has unreferenced initializers {unreferenced_initializers[:5]}")
    for initializer in graph.initializer:
        initializer.name = canonical_names[initializer.name]
    for value_info in graph.value_info:
        value_info.name = canonical_name(value_info.name)

    def canonical_order(name: str) -> int:
        return int(name.rsplit("_", 1)[1])

    sorted_initializers = sorted((copy.deepcopy(i) for i in graph.initializer), key=lambda i: canonical_order(i.name))
    sorted_value_infos = sorted((copy.deepcopy(v) for v in graph.value_info), key=lambda v: canonical_order(v.name))
    del graph.initializer[:]
    graph.initializer.extend(sorted_initializers)
    del graph.value_info[:]
    graph.value_info.extend(sorted_value_infos)


def drop_unused_opset_imports(model) -> None:
    """Keep only opset imports for domains the graph actually uses.

    tf2onnx always declares ``ai.onnx.ml``; dropping unused domains keeps the
    declared surface equal to the real one for mobile op audits.
    """
    used_domains = {node.domain for node in model.graph.node} | {""}
    retained_imports = [
        opset_import for opset_import in model.opset_import if opset_import.domain in used_domains
    ]
    del model.opset_import[:]
    model.opset_import.extend(retained_imports)


def annotate_yamnet_model(model, saved_model_pb_sha256_hex: str) -> None:
    from minimappr.classifiers.yamnet import (  # noqa: PLC0415
        YAMNET_MAX_INPUT_GAIN,
        YAMNET_PREPROCESS_FINGERPRINT,
        YAMNET_PREPROCESS_VERSION,
        YAMNET_TARGET_RMS,
    )

    metadata = {
        "source": "tfhub google/yamnet/1 SavedModel (minimappr/assets/yamnet)",
        "source_saved_model_pb_sha256": saved_model_pb_sha256_hex,
        "input_sample_rate_hz": str(YAMNET_SAMPLE_RATE_HZ),
        "input_layout": "mono float32 waveform [samples], range [-1, 1]",
        "preprocessing_outside_model": YAMNET_PREPROCESS_VERSION,
        "preprocessing_fingerprint": YAMNET_PREPROCESS_FINGERPRINT,
        "preprocessing_target_rms": repr(float(YAMNET_TARGET_RMS)),
        "preprocessing_max_input_gain": repr(float(YAMNET_MAX_INPUT_GAIN)),
    }
    del model.metadata_props[:]
    for key, value in sorted(metadata.items()):
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    model.doc_string = "YAMNet (Apache-2.0) with in-graph log-mel front end; exported by scripts/export_yamnet_onnx.py"


def describe_onnx_model(model_path: Path):
    import onnx  # noqa: PLC0415

    model = onnx.load(str(model_path))
    default_opset = next(
        opset_import.version
        for opset_import in model.opset_import
        if opset_import.domain in DEFAULT_ONNX_DOMAINS
    )
    operator_types = tuple(
        sorted(
            f"{node.domain}:{node.op_type}" if node.domain not in DEFAULT_ONNX_DOMAINS else node.op_type
            for node in {(n.domain, n.op_type): n for n in model.graph.node}.values()
        )
    )
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    return ExportedModelRecord(
        file_name=model_path.name,
        size_bytes=model_path.stat().st_size,
        sha256_hex=file_sha256_hex(model_path),
        opset=int(default_opset),
        operator_types=operator_types,
        input_names=tuple(i.name for i in model.graph.input if i.name not in initializer_names),
        output_names=tuple(o.name for o in model.graph.output),
    )


def count_operator_nodes(model_path: Path) -> dict[str, int]:
    import onnx  # noqa: PLC0415

    model = onnx.load(str(model_path))
    return dict(sorted(collections.Counter(node.op_type for node in model.graph.node).items()))


def verify_runs_on_onnxruntime_cpu(model_path: Path) -> None:
    """Load with only the CPU execution provider and run one 0.975 s window.

    The Android AAR is a full ORT build with the same CPU kernel set, so a clean
    CPU-EP load here is the meaningful "runs on the phone's runtime" check.
    """
    import numpy as np  # noqa: PLC0415

    from minimappr.classifiers.onnxruntime_loading import import_onnxruntime  # noqa: PLC0415

    ort = import_onnxruntime()

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    probe_waveform = np.zeros(YAMNET_SAMPLE_RATE_HZ, dtype=np.float32)
    scores, embeddings, log_mel = session.run(None, {YAMNET_INPUT_NAME: probe_waveform})
    if scores.shape[1] != YAMNET_SCORE_CLASS_COUNT or embeddings.shape[1] != YAMNET_EMBEDDING_DIMENSION:
        raise RuntimeError(f"Unexpected YAMNet ONNX output shapes {scores.shape} {embeddings.shape}")
    if log_mel.shape[1] != YAMNET_LOG_MEL_BIN_COUNT:
        raise RuntimeError(f"Unexpected log-mel shape {log_mel.shape}")


def export_yamnet_onnx(
    output_path: Path,
    saved_model_directory: Path = YAMNET_SAVED_MODEL_DIRECTORY,
) -> Path:
    import onnx  # noqa: PLC0415

    from minimappr.classifiers.yamnet_model import validate_yamnet_model_asset  # noqa: PLC0415

    validate_yamnet_model_asset(saved_model_directory)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="yamnet_onnx_") as temporary_directory:
        raw_output_path = Path(temporary_directory) / "yamnet_raw.onnx"
        run_tf2onnx_conversion(saved_model_directory, raw_output_path)
        model = onnx.load(str(raw_output_path))
    rename_graph_outputs(model, YAMNET_OUTPUT_RENAMES)
    canonicalize_tensor_and_node_names(model)
    drop_unused_opset_imports(model)
    annotate_yamnet_model(model, file_sha256_hex(saved_model_directory / "saved_model.pb"))
    onnx.checker.check_model(model)
    onnx.save(model, str(output_path))
    verify_runs_on_onnxruntime_cpu(output_path)
    return output_path


def copy_drone_head(output_directory: Path) -> tuple[Path, Path]:
    if not DRONE_HEAD_MODEL_PATH.is_file() or not DRONE_HEAD_METADATA_PATH.is_file():
        raise FileNotFoundError(f"Drone head model/metadata missing under {DRONE_HEAD_MODEL_PATH.parent}")
    copied_model_path = output_directory / DRONE_HEAD_ONNX_FILE_NAME
    copied_metadata_path = output_directory / DRONE_HEAD_METADATA_FILE_NAME
    shutil.copyfile(DRONE_HEAD_MODEL_PATH, copied_model_path)
    shutil.copyfile(DRONE_HEAD_METADATA_PATH, copied_metadata_path)
    return copied_model_path, copied_metadata_path


def write_models_manifest(output_directory: Path, model_paths: list[Path], metadata_path: Path) -> Path:
    from minimappr.classifiers.yamnet import YAMNET_PREPROCESS_FINGERPRINT  # noqa: PLC0415

    entries = []
    for model_path in model_paths:
        record = describe_onnx_model(model_path)
        entries.append(
            {
                "file_name": record.file_name,
                "size_bytes": record.size_bytes,
                "sha256": record.sha256_hex,
                "opset": record.opset,
                "operator_types": list(record.operator_types),
                "operator_node_counts": count_operator_nodes(model_path),
                "inputs": list(record.input_names),
                "outputs": list(record.output_names),
            }
        )
    entries.append(
        {
            "file_name": metadata_path.name,
            "size_bytes": metadata_path.stat().st_size,
            "sha256": file_sha256_hex(metadata_path),
        }
    )
    manifest = {
        "generator": "scripts/export_yamnet_onnx.py",
        "yamnet_preprocess_fingerprint": YAMNET_PREPROCESS_FINGERPRINT,
        "files": entries,
    }
    manifest_path = output_directory / MODELS_MANIFEST_FILE_NAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def export_field_app_models(output_directory: Path) -> Path:
    """Export YAMNet, copy the drone head, write the manifest; return the manifest path."""
    output_directory.mkdir(parents=True, exist_ok=True)
    yamnet_path = export_yamnet_onnx(output_directory / YAMNET_ONNX_FILE_NAME)
    drone_head_path, drone_head_metadata_path = copy_drone_head(output_directory)
    return write_models_manifest(output_directory, [yamnet_path, drone_head_path], drone_head_metadata_path)


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help=f"Directory for yamnet.onnx, drone_head.onnx and the manifest (default: {DEFAULT_OUTPUT_DIRECTORY})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    manifest_path = export_field_app_models(arguments.output_dir.resolve())
    logger.info("Wrote %s", manifest_path)
    print(manifest_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
