#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/train_xense_vision_act.sh DATASET_ROOT ARTIFACTS_ROOT

Audit and cache the filtered Xense dataset when needed, then train B0, the
vision-only ACT policy. This engineering configuration reuses one acquisition
group across train/val/test and is not eligible for formal paper evaluation.
EOF
}

if (( $# != 2 )); then
  usage >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET_ROOT="$1"
ARTIFACTS_ROOT="$2"
CONFIG="${PROJECT_ROOT}/configs/xense_vision_act.yaml"

if [[ ! -d "${DATASET_ROOT}" ]]; then
  echo "error: DATASET_ROOT is not a directory: ${DATASET_ROOT}" >&2
  exit 2
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "error: PYTHON_BIN is not executable: ${PYTHON_BIN}" >&2
  exit 127
fi
for command_name in ffmpeg ffprobe; do
  if ! command -v "${command_name}" >/dev/null 2>&1; then
    echo "error: required command is unavailable: ${command_name}" >&2
    exit 127
  fi
done

DATASET_ROOT="$(cd -- "${DATASET_ROOT}" && pwd -P)"
mkdir -p -- "${ARTIFACTS_ROOT}"
ARTIFACTS_ROOT="$(cd -- "${ARTIFACTS_ROOT}" && pwd -P)"

case "${ARTIFACTS_ROOT}/" in
  "${DATASET_ROOT}/"*)
    echo "error: ARTIFACTS_ROOT must not be inside DATASET_ROOT" >&2
    exit 2
    ;;
esac

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
PAPER1_CLI=("${PYTHON_BIN}" -m paper1_taco.cli)
COMMON_ARGS=(
  --config "${CONFIG}"
  --dataset-root "${DATASET_ROOT}"
  --artifacts-root "${ARTIFACTS_ROOT}"
)

if [[ ! -f "${ARTIFACTS_ROOT}/cache/cache_manifest.json" ]]; then
  echo "[1/3] audit filtered Xense dataset"
  "${PAPER1_CLI[@]}" audit "${COMMON_ARGS[@]}" \
    --report "${ARTIFACTS_ROOT}/data_audit.json"

  echo "[2/3] prepare deterministic image cache"
  "${PAPER1_CLI[@]}" prepare "${COMMON_ARGS[@]}"
else
  echo "[1/3] reuse existing cache after built-in source/config verification"
  echo "[2/3] cache preparation skipped"
fi

echo "[3/3] train B0 vision-only ACT"
"${PAPER1_CLI[@]}" train "${COMMON_ARGS[@]}" \
  --variant B0 \
  --device auto
