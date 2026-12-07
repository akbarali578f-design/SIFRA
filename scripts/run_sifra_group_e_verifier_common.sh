#!/bin/bash

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <nodefense|sifra> <seed>"
  exit 2
fi

MODE=$1
SEED=$2
ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
RESULT_DIR=${ROOT}/results/sifra_formal/group_E
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"

case "${SEED}" in
  7) INDEX=0 ;;
  42) INDEX=1 ;;
  123) INDEX=2 ;;
  *) echo "Unsupported seed: ${SEED}"; exit 2 ;;
esac

if [[ "${MODE}" == "nodefense" ]]; then
  MODEL_DIR=${ROOT}/models/sifra_formal/group_A/A1-nodefense-B50000-E30-S${SEED}-207947_${INDEX}
  EXPECTED_ARGS=()
elif [[ "${MODE}" == "sifra" ]]; then
  MODEL_DIR=${ROOT}/models/sifra_formal/group_A/A3-sifra-s0.20-B50000-E30-S${SEED}-208063_${INDEX}
  EXPECTED_ARGS=(--expected-user user-0017)
else
  echo "Unsupported mode: ${MODE}"
  exit 2
fi

mkdir -p "${RESULT_DIR}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

echo "===== SIFRA formal E4 verifier ablation started: $(date) ====="
echo "Mode: ${MODE}"
echo "Seed: ${SEED}"
echo "Model directory: ${MODEL_DIR}"

test -s "${MODEL_DIR}/transferset.pickle"
test -s "${MODEL_DIR}/checkpoint.50000.pth.tar"
test -s "${MODEL_DIR}/sifra_v2_metadata.pt"
"${PYTHON}" -m py_compile scripts/evaluate_sifra_verifier_ablation.py
nvidia-smi

for SOURCE in transfer substitute; do
  OUTPUT=${RESULT_DIR}/E4-${MODE}-S${SEED}-${SOURCE}.json
  "${PYTHON}" scripts/evaluate_sifra_verifier_ablation.py \
    "${MODEL_DIR}" --output "${OUTPUT}" --source "${SOURCE}" \
    --mode "${MODE}" --secret "${SECRET}" --candidate-count 1000 \
    --budget 50000 --alpha 0.001 --minimum-trials 30 --device-id 0 \
    "${EXPECTED_ARGS[@]}"
  test -s "${OUTPUT}"
done

echo "===== SIFRA formal E4 verifier ablation completed: $(date) ====="
