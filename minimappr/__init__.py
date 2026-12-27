"""MinimapPR package."""

import os

# TensorFlow's oneDNN kernels are generated per clip length and per thread and
# then kept, which held gigabytes on a long-running server. TensorFlow reads
# this only while loading, so it is set here, before any module can import it.
# A value the operator set wins; scripts/bench/yamnet_onednn_gate.py compares both.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# ONNX Runtime reports device, model and performance data to Microsoft by
# default, beginning when it is imported; it reads this only then.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

__all__ = ["__version__"]
__version__ = "0.3.0"
