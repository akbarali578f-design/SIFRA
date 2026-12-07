#!/bin/bash
#SBATCH --job-name=sifra_D4
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-D4-%A_%a.out
#SBATCH --error=slurm-sifra-D4-%A_%a.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail
ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
SEEDS=(7 42 123)
TASK=${SLURM_ARRAY_TASK_ID}
SEED=${SEEDS[${TASK}]}
MODEL_DIR=${ROOT}/models/sifra_formal/group_A/A1-nodefense-B50000-E30-S${SEED}-207947_${TASK}
OUTPUT=${ROOT}/results/sifra_formal/group_D/D4-null-stress-S${SEED}.json

cd "${ROOT}"
mkdir -p "${ROOT}/results/sifra_formal/group_D" "${ROOT}/logs"
export PYTHONPATH="${ROOT}:${ROOT}/scripts:${PYTHONPATH:-}"

echo "===== SIFRA formal D4 null stress started: $(date) ====="
echo "Seed: ${SEED}"
echo "Model directory: ${MODEL_DIR}"
test -s "${MODEL_DIR}/transferset.pickle"
test -s "${MODEL_DIR}/checkpoint.50000.pth.tar"
"${PYTHON}" -m py_compile \
  scripts/evaluate_sifra_attribution_scale.py \
  scripts/stress_sifra_false_accept.py
nvidia-smi
"${PYTHON}" scripts/stress_sifra_false_accept.py \
  "${MODEL_DIR}" --output "${OUTPUT}" --seed "${SEED}" \
  --trials 1000 --candidate-count 1000 --budget 50000 --device-id 0
test -s "${OUTPUT}"
echo "===== SIFRA formal D4 null stress completed: $(date) ====="
