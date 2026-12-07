#!/bin/bash

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 <candidate-count> <nodefense|sifra> <seed>"
  exit 2
fi

CANDIDATE_COUNT=$1
MODE=$2
SEED=$3
case "${CANDIDATE_COUNT}" in
  100) GROUP=D1 ;;
  1000) GROUP=D2 ;;
  10000) GROUP=D3 ;;
  *) echo "Unsupported candidate count: ${CANDIDATE_COUNT}"; exit 2 ;;
esac
case "${SEED}" in
  7) INDEX=0 ;;
  42) INDEX=1 ;;
  123) INDEX=2 ;;
  *) echo "Unsupported seed: ${SEED}"; exit 2 ;;
esac
if [[ "${MODE}" != "nodefense" && "${MODE}" != "sifra" ]]; then
  echo "Unsupported mode: ${MODE}"
  exit 2
fi

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"
RESULT_DIR=${ROOT}/results/sifra_formal/group_D

if [[ "${MODE}" == "nodefense" ]]; then
  MODEL_DIR=${ROOT}/models/sifra_formal/group_A/A1-nodefense-B50000-E30-S${SEED}-207947_${INDEX}
  EXPECTED_ARGS=()
else
  MODEL_DIR=${ROOT}/models/sifra_formal/group_A/A3-sifra-s0.20-B50000-E30-S${SEED}-208063_${INDEX}
  EXPECTED_ARGS=(--expected-user user-0017)
fi

mkdir -p "${RESULT_DIR}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

echo "===== SIFRA formal ${GROUP} attribution-scale started: $(date) ====="
echo "Candidates: ${CANDIDATE_COUNT}"
echo "Mode: ${MODE}"
echo "Seed: ${SEED}"
echo "Model directory: ${MODEL_DIR}"

test -s "${MODEL_DIR}/transferset.pickle"
test -s "${MODEL_DIR}/checkpoint.50000.pth.tar"
"${PYTHON}" -m py_compile scripts/evaluate_sifra_attribution_scale.py
nvidia-smi

for SOURCE in transfer substitute; do
  OUTPUT=${RESULT_DIR}/${GROUP}-${MODE}-S${SEED}-${SOURCE}.json
  "${PYTHON}" scripts/evaluate_sifra_attribution_scale.py \
    "${MODEL_DIR}" --output "${OUTPUT}" --source "${SOURCE}" \
    --budget 50000 --candidate-count "${CANDIDATE_COUNT}" \
    --secret "${SECRET}" --payload-bits 40 --bits-per-class 4 \
    --device-id 0 "${EXPECTED_ARGS[@]}"
  test -s "${OUTPUT}"
done

echo "===== SIFRA formal ${GROUP} attribution-scale completed: $(date) ====="
