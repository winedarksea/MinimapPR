#!/usr/bin/env bash
# Pushes the BirdNET+ V3 FP16-pruned ONNX model and its label CSV to the
# field app's getExternalFilesDir("models") on one device. The model stays
# out of the APK so USB reinstalls stay fast.
#
# Usage: push_birdnet_model.sh [serial]
#   serial  adb serial; defaults to $ANDROID_SERIAL, else the only device.
#
# Source directory, first that holds both files:
#   $BIRDNET_V3_MODEL_DIR
#   <this checkout>/data/models/birdnet_v3      (python scripts/fetch_birdnet_v3.py)
#   <main worktree>/data/models/birdnet_v3      (data/ is gitignored, so worktrees lack it)
# Files already on the device with the expected size are not re-pushed.
# File names must match FieldClassifierConfiguration.modelFileName / labelsFileName.
set -euo pipefail

APPLICATION_ID="com.minimappr.field"
MODEL_FILE_NAME="BirdNET+_V3.0_Global_12K_FP16_pruned.onnx"
LABELS_FILE_NAME="BirdNET+_V3.0_Global_12K_Labels.csv"
# Pinned sizes from scripts/fetch_birdnet_v3.py (which also verifies the hashes).
MODEL_FILE_BYTES=72317224
LABELS_FILE_BYTES=8007144
DEVICE_MODEL_DIRECTORY="/sdcard/Android/data/${APPLICATION_ID}/files/models"
REPOSITORY_RELATIVE_MODEL_DIRECTORY="data/models/birdnet_v3"

SCRIPT_DIRECTORY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd "${SCRIPT_DIRECTORY}/../.." && pwd)"

if [[ $# -gt 1 ]]; then
  echo "usage: $0 [serial]" >&2
  exit 2
fi
if [[ $# -eq 1 ]]; then
  export ANDROID_SERIAL="$1"
fi

ADB_EXECUTABLE="${ADB:-}"
if [[ -z "${ADB_EXECUTABLE}" ]]; then
  if command -v adb >/dev/null 2>&1; then
    ADB_EXECUTABLE="$(command -v adb)"
  else
    ADB_EXECUTABLE="${HOME}/Library/Android/sdk/platform-tools/adb"
  fi
fi

directory_has_model_files() {
  [[ -f "$1/${MODEL_FILE_NAME}" && -f "$1/${LABELS_FILE_NAME}" ]]
}

candidate_directories=()
[[ -n "${BIRDNET_V3_MODEL_DIR:-}" ]] && candidate_directories+=("${BIRDNET_V3_MODEL_DIR}")
candidate_directories+=("${REPOSITORY_ROOT}/${REPOSITORY_RELATIVE_MODEL_DIRECTORY}")
if git_common_directory="$(git -C "${REPOSITORY_ROOT}" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"; then
  candidate_directories+=("$(dirname "${git_common_directory}")/${REPOSITORY_RELATIVE_MODEL_DIRECTORY}")
fi

source_directory=""
for candidate in "${candidate_directories[@]}"; do
  if directory_has_model_files "${candidate}"; then
    source_directory="${candidate}"
    break
  fi
done
if [[ -z "${source_directory}" ]]; then
  echo "BirdNET V3 model not found in: ${candidate_directories[*]}" >&2
  echo "Run: python scripts/fetch_birdnet_v3.py  (or set BIRDNET_V3_MODEL_DIR)" >&2
  exit 1
fi

local_file_bytes() {
  stat -f %z "$1" 2>/dev/null || stat -c %s "$1"
}

device_file_bytes() {
  "${ADB_EXECUTABLE}" shell "stat -c %s '$1' 2>/dev/null || echo missing" | tr -d '\r'
}

push_if_needed() {
  local file_name="$1" expected_bytes="$2"
  local source_path="${source_directory}/${file_name}"
  local device_path="${DEVICE_MODEL_DIRECTORY}/${file_name}"
  local actual_bytes
  actual_bytes="$(local_file_bytes "${source_path}")"
  if [[ "${actual_bytes}" != "${expected_bytes}" ]]; then
    echo "${source_path} is ${actual_bytes} bytes, expected ${expected_bytes}; re-run scripts/fetch_birdnet_v3.py" >&2
    exit 1
  fi
  if [[ "$(device_file_bytes "${device_path}")" == "${expected_bytes}" ]]; then
    echo "ok (already on device) ${file_name}"
    return
  fi
  "${ADB_EXECUTABLE}" push "${source_path}" "${device_path}"
  if [[ "$(device_file_bytes "${device_path}")" != "${expected_bytes}" ]]; then
    echo "push of ${file_name} did not land with the expected size" >&2
    exit 1
  fi
  echo "ok (pushed) ${file_name}"
}

"${ADB_EXECUTABLE}" wait-for-device
"${ADB_EXECUTABLE}" shell mkdir -p "${DEVICE_MODEL_DIRECTORY}"
echo "source: ${source_directory}"
echo "device: $("${ADB_EXECUTABLE}" get-serialno) -> ${DEVICE_MODEL_DIRECTORY}"
push_if_needed "${MODEL_FILE_NAME}" "${MODEL_FILE_BYTES}"
push_if_needed "${LABELS_FILE_NAME}" "${LABELS_FILE_BYTES}"
