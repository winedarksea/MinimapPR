"""The shipped drone head was trained at 32x YAMNet gain; every default must agree with it."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path

import pytest

from minimappr.audio_processing.profiles import load_audio_processing_configuration, profile_fingerprint
from minimappr.classifiers import factory
from minimappr.classifiers.drone_head import DroneHeadClassifier, PreprocessingProfileMismatchError
from minimappr.classifiers.routing import default_routing
from minimappr.classifiers.yamnet import (
    YAMNET_MAX_INPUT_GAIN,
    YAMNET_PREPROCESS_VERSION,
    yamnet_preprocess_fingerprint,
)
from minimappr.config import Settings

pytest.importorskip("onnxruntime")

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TRACKED_PROFILE_PATH = REPOSITORY_ROOT / "data" / "audio_processing.json"
SERVER_HEAD_PATH = REPOSITORY_ROOT / "data" / "models" / "drone_head.onnx"
SERVER_METADATA_PATH = REPOSITORY_ROOT / "data" / "models" / "drone_head.metadata.json"
FIELD_APP_METADATA_PATH = (
    REPOSITORY_ROOT / "field-app/androidApp/src/main/assets/models/drone_head/drone_head.metadata.json"
)
FIELD_APP_CATALOG_PATH = (
    REPOSITORY_ROOT / "field-app/shared/src/commonMain/kotlin/com/minimappr/field/models/FieldModelCatalog.kt"
)


def _build_shipped_drone_head(profile_path: Path):
    spec = dataclasses.replace(default_routing().classifiers["drone_head"], model_path=str(SERVER_HEAD_PATH))
    return factory._build_backend(spec, Settings(audio_processing_config_path=profile_path))


def _fingerprint_without_profile_file(tmp_path: Path) -> str:
    return profile_fingerprint(load_audio_processing_configuration(tmp_path / "absent.json").profile("yamnet"))


@pytest.mark.parametrize("with_profile_file", [True, False])
def test_shipped_drone_head_loads_with_and_without_profile_file(tmp_path: Path, with_profile_file: bool) -> None:
    profile_path = TRACKED_PROFILE_PATH if with_profile_file else tmp_path / "absent.json"
    assert isinstance(_build_shipped_drone_head(profile_path), DroneHeadClassifier)


def test_shipped_drone_head_still_refuses_a_different_profile(tmp_path: Path) -> None:
    document = json.loads(TRACKED_PROFILE_PATH.read_text(encoding="utf-8"))
    document["profiles"]["yamnet"]["stages"][1]["max_gain_db"] = 20.0 * math.log10(64.0)
    profile_path = tmp_path / "audio_processing.json"
    profile_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(PreprocessingProfileMismatchError):
        _build_shipped_drone_head(profile_path)


def test_every_server_default_is_the_tracked_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINIMAPPR_YAMNET_MAX_INPUT_GAIN", raising=False)
    tracked = profile_fingerprint(load_audio_processing_configuration(TRACKED_PROFILE_PATH).profile("yamnet"))
    assert _fingerprint_without_profile_file(tmp_path) == tracked
    assert yamnet_preprocess_fingerprint() == tracked
    assert YAMNET_MAX_INPUT_GAIN == 32.0
    assert Settings().yamnet_max_input_gain == 32.0
    assert Settings.from_env().yamnet_max_input_gain == 32.0


def test_both_metadata_copies_state_the_gain_the_head_was_trained_with(tmp_path: Path) -> None:
    assert SERVER_METADATA_PATH.read_bytes() == FIELD_APP_METADATA_PATH.read_bytes()
    preprocessing = json.loads(SERVER_METADATA_PATH.read_text(encoding="utf-8"))["preprocessing"]
    assert preprocessing["fingerprint"] == _fingerprint_without_profile_file(tmp_path)
    assert preprocessing["max_input_gain"] == 32.0
    assert preprocessing["version"] == YAMNET_PREPROCESS_VERSION


def test_field_app_pins_the_current_drone_head_metadata() -> None:
    digest = hashlib.sha256(FIELD_APP_METADATA_PATH.read_bytes()).hexdigest()
    assert digest in FIELD_APP_CATALOG_PATH.read_text(encoding="utf-8")


def test_training_metadata_records_the_profile_it_used(tmp_path: Path) -> None:
    from minimappr.training.preprocessing_metadata import preprocessing_metadata

    document = json.loads(TRACKED_PROFILE_PATH.read_text(encoding="utf-8"))
    gain_stage = document["profiles"]["yamnet"]["stages"][1]
    gain_stage["max_gain_db"] = 20.0 * math.log10(8.0)
    gain_stage["target_rms_dbfs"] = 20.0 * math.log10(0.05)
    profile_path = tmp_path / "audio_processing.json"
    profile_path.write_text(json.dumps(document), encoding="utf-8")
    profile = load_audio_processing_configuration(profile_path).profile("yamnet")

    assert preprocessing_metadata(profile) == {
        "version": YAMNET_PREPROCESS_VERSION,
        "profile": "yamnet",
        "fingerprint": profile_fingerprint(profile),
        "target_rms": 0.05,
        "max_input_gain": 8.0,
    }
