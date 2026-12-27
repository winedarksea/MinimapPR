"""MinimapPR package."""

import os

# TensorFlow's oneDNN kernels are generated per clip length and per thread and
# then kept, which held gigabytes on a long-running server. TensorFlow reads
# this only while loading, so it is set here, before any module can import it.
# A value the operator set wins; scripts/bench/yamnet_onednn_gate.py compares both.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# Newer ONNX Runtime versions (1.29 and later; Linux and macOS) report device,
# model and performance data to Microsoft, beginning when they are imported, and
# read this only then. An empty value would allow it, so it counts as not set.
# For Windows see classifiers/onnxruntime_loading.py.
if not os.environ.get("ORT_DISABLE_TELEMETRY", "").strip():
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"

__all__ = ["__version__"]
__version__ = "0.3.0"
