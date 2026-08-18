#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/smoke_test.sh [EMPTY_WORK_DIR]

Run the complete synthetic CPU pipeline:
  make-synthetic -> audit -> prepare -> B0 -> B1 -> evaluate -> compare

If EMPTY_WORK_DIR is omitted, a new directory is created under /tmp and kept
for inspection. Synthetic results are infrastructure checks, not paper data.
EOF
}

if (( $# > 1 )); then
  usage >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
PAPER1_PYTHON_BIN="${PYTHON_BIN:-python}"

if (( $# == 1 )); then
  SMOKE_WORK_DIR="$1"
  mkdir -p -- "${SMOKE_WORK_DIR}"
  SMOKE_WORK_DIR="$(cd -- "${SMOKE_WORK_DIR}" && pwd -P)"
  if [[ -n "$(find "${SMOKE_WORK_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "error: EMPTY_WORK_DIR must be empty: ${SMOKE_WORK_DIR}" >&2
    exit 2
  fi
else
  SMOKE_WORK_DIR="$(mktemp -d /tmp/paper1-taco-smoke.XXXXXX)"
fi

for command_name in "${PAPER1_PYTHON_BIN}" ffmpeg ffprobe; do
  if ! command -v "${command_name}" >/dev/null 2>&1; then
    echo "error: required command is unavailable: ${command_name}" >&2
    exit 127
  fi
done

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
SMOKE_CONFIG="${PROJECT_ROOT}/configs/smoke.yaml"
SMOKE_DATASET_ROOT="${SMOKE_WORK_DIR}/dataset"
SMOKE_ARTIFACTS_ROOT="${SMOKE_WORK_DIR}/artifacts"
SMOKE_REPORT_ROOT="${SMOKE_ARTIFACTS_ROOT}/evaluation"
PAPER1_CLI=("${PAPER1_PYTHON_BIN}" -m paper1_taco.cli)
COMMON_ARGS=(
  --config "${SMOKE_CONFIG}"
  --dataset-root "${SMOKE_DATASET_ROOT}"
  --artifacts-root "${SMOKE_ARTIFACTS_ROOT}"
)

echo "[1/8] create synthetic LeRobot v2.1 fixture"
"${PAPER1_CLI[@]}" make-synthetic \
  --output "${SMOKE_DATASET_ROOT}" \
  --episodes 6 \
  --frames 12 \
  --seed 7

echo "[2/8] audit synthetic fixture"
"${PAPER1_CLI[@]}" audit "${COMMON_ARGS[@]}" \
  --report "${SMOKE_ARTIFACTS_ROOT}/data_audit.json"

echo "[3/8] prepare deterministic cache"
"${PAPER1_CLI[@]}" prepare "${COMMON_ARGS[@]}"

echo "[4/8] train B0 vision-only for one step"
SMOKE_B0_CHECKPOINT="$("${PAPER1_CLI[@]}" train "${COMMON_ARGS[@]}" \
  --variant B0 --device cpu --max-steps 1)"
test -f "${SMOKE_B0_CHECKPOINT}"

echo "[5/8] train B1 visuotactile for one step"
SMOKE_B1_CHECKPOINT="$("${PAPER1_CLI[@]}" train "${COMMON_ARGS[@]}" \
  --variant B1 --device cpu --max-steps 1)"
test -f "${SMOKE_B1_CHECKPOINT}"

mkdir -p -- "${SMOKE_REPORT_ROOT}"

echo "[6/8] evaluate B0"
"${PAPER1_CLI[@]}" evaluate "${COMMON_ARGS[@]}" \
  --checkpoint "${SMOKE_B0_CHECKPOINT}" \
  --split test \
  --device cpu \
  --output "${SMOKE_REPORT_ROOT}/B0_test.json"

echo "[7/8] evaluate B1"
"${PAPER1_CLI[@]}" evaluate "${COMMON_ARGS[@]}" \
  --checkpoint "${SMOKE_B1_CHECKPOINT}" \
  --split test \
  --device cpu \
  --output "${SMOKE_REPORT_ROOT}/B1_test.json"

echo "[8/8] compare B0/B1 and run B1 tactile ablations"
"${PAPER1_CLI[@]}" compare "${COMMON_ARGS[@]}" \
  --b0-checkpoint "${SMOKE_B0_CHECKPOINT}" \
  --b1-checkpoint "${SMOKE_B1_CHECKPOINT}" \
  --split test \
  --device cpu \
  --output "${SMOKE_REPORT_ROOT}/B0_vs_B1_test.json"

echo "smoke test PASS"
echo "artifacts retained at: ${SMOKE_WORK_DIR}"

