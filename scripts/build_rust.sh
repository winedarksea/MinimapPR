#!/usr/bin/env bash
# Build MinimapPR Rust deliverables.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_FRONTEND=0
BUILD_SIDECAR=0

if [[ $# -eq 0 ]]; then
  BUILD_FRONTEND=1
  BUILD_SIDECAR=1
fi

for arg in "$@"; do
  case "$arg" in
    --frontend) BUILD_FRONTEND=1 ;;
    --sidecar) BUILD_SIDECAR=1 ;;
    --all) BUILD_FRONTEND=1; BUILD_SIDECAR=1 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

if [[ "$BUILD_FRONTEND" -eq 1 ]]; then
  cd "$REPO_ROOT/minimappr-frontend"
  # Trunk 0.21 passes NO_COLOR through to Cargo, which only accepts true/false.
  NO_COLOR=false trunk build --release
  DIST="$REPO_ROOT/minimappr/frontend"
  echo "Frontend built -> $DIST"
  ls -lh "$DIST/"
  if ! ls "$DIST/"*.wasm 1>/dev/null 2>&1; then
    echo "ERROR: no .wasm file found in $DIST; aborting." >&2
    exit 1
  fi
fi

if [[ "$BUILD_SIDECAR" -eq 1 ]]; then
  # The sidecar is a root-workspace member; its binary lands in the workspace
  # target dir (honours CARGO_TARGET_DIR), so ask cargo rather than assume.
  cd "$REPO_ROOT"
  cargo build --release --package minimappr-ingest-sidecar --bin minimappr-ingest-sidecar
  TARGET_DIR="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
  SIDECAR_FILE=minimappr-ingest-sidecar
  case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) SIDECAR_FILE="$SIDECAR_FILE.exe" ;; esac
  mkdir -p "$REPO_ROOT/dist"
  cp "$TARGET_DIR/release/$SIDECAR_FILE" "$REPO_ROOT/dist/$SIDECAR_FILE"
  echo "Ingest sidecar built -> $REPO_ROOT/dist/$SIDECAR_FILE"
  ls -lh "$REPO_ROOT/dist/$SIDECAR_FILE"
fi
