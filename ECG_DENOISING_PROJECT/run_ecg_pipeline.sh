#!/usr/bin/env bash
set -euo pipefail

# Determine project root relative to this script
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_ECG="$PROJECT_ROOT/example_data/ecg_orig.npy"
DEFAULT_GAPS="$PROJECT_ROOT/example_data/gaps_indices.json"
DEFAULT_CONFIG="$PROJECT_ROOT/example_data/pipeline_config.yaml"
DEFAULT_OUTPUT_DIR="$PROJECT_ROOT/outputs"

if [[ $# -ge 2 ]]; then
  ECG_PATH="$1"
  GAPS_PATH="$2"
  shift 2
else
  if [[ $# -eq 1 ]]; then
    echo "Error: provide both ECG and gaps files, or none to use bundled examples." >&2
    exit 1
  fi
  echo "Using bundled example data. Supply <ecg.npy> <gaps.json|txt> to override." >&2
  ECG_PATH="$DEFAULT_ECG"
  GAPS_PATH="$DEFAULT_GAPS"
fi

if [[ ! -f "$ECG_PATH" ]]; then
  echo "ECG file not found: $ECG_PATH" >&2
  exit 1
fi

if [[ ! -f "$GAPS_PATH" ]]; then
  echo "Gaps file not found: $GAPS_PATH" >&2
  exit 1
fi

CONFIG_FILE="${CONFIG:-${ECG_PIPELINE_CONFIG:-}}"
if [[ -z "$CONFIG_FILE" && -f "$DEFAULT_CONFIG" ]]; then
  CONFIG_FILE="$DEFAULT_CONFIG"
fi

CONFIG_ARGS=()
if [[ -n "${CONFIG_FILE:-}" ]]; then
  CONFIG_ARGS=(--config "$CONFIG_FILE")
fi

OUTPUT_DIR="${OUTPUT_DIR:-${ECG_PIPELINE_OUTPUT_DIR:-$DEFAULT_OUTPUT_DIR}}"
mkdir -p "$OUTPUT_DIR"

EXTRA_ARGS=("$@")

exec python3 -m ecg_pipeline.cli "$ECG_PATH" "$GAPS_PATH" "${CONFIG_ARGS[@]}" --output-dir "$OUTPUT_DIR" "${EXTRA_ARGS[@]}"
