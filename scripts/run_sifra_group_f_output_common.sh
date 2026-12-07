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
  echo "Usage: $0 <rounding|topk|temperature|noise> <seed>"
  exit 2
fi

ATTACK=$1
SEED=$2
case "${SEED}" in
  7) INDEX=0 ;;
  42) INDEX=1 ;;
  123) INDEX=2 ;;
  *) echo "Unsupported seed: ${SEED}"; exit 2 ;;
esac
case "${ATTACK}" in
  rounding) GROUP=F1 ;;
  topk) GROUP=F2 ;;
  temperature) GROUP=F3 ;;
  noise) GROUP=F4 ;;
  *) echo "Unsupported attack: ${ATTACK}"; exit 2 ;;
esac

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
MODEL_DIR=${ROOT}/models/sifra_formal/group_A/A3-sifra-s0.20-B50000-E30-S${SEED}-208063_${INDEX}
RESULT_DIR=${ROOT}/results/sifra_formal/group_F
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"

mkdir -p "${RESULT_DIR}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}

echo "===== SIFRA formal ${GROUP} output-removal started: $(date) ====="
echo "Attack: ${ATTACK}"
echo "Seed: ${SEED}"
echo "Model directory: ${MODEL_DIR}"

test -s "${MODEL_DIR}/transferset.pickle"
test -s "${MODEL_DIR}/checkpoint.50000.pth.tar"
test -s "${MODEL_DIR}/sifra_v2_metadata.pt"
"${PYTHON}" -m py_compile scripts/evaluate_sifra_removal_robustness.py
nvidia-smi

for SOURCE in transfer substitute; do
  OUTPUT=${RESULT_DIR}/${GROUP}-${ATTACK}-S${SEED}-${SOURCE}.json
  "${PYTHON}" scripts/evaluate_sifra_removal_robustness.py \
    "${MODEL_DIR}" --output "${OUTPUT}" --attack "${ATTACK}" \
    --source "${SOURCE}" --seed "${SEED}" --budget 50000 \
    --candidate-count 1000 --expected-user user-0017 \
    --secret "${SECRET}" --device-id 0
  test -s "${OUTPUT}"
done

echo "===== SIFRA formal ${GROUP} output-removal completed: $(date) ====="
