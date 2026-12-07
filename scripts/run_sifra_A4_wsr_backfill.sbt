#!/bin/bash
#SBATCH --job-name=sifra_A4_wsr
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-A4-wsr-%A_%a.out
#SBATCH --error=slurm-sifra-A4-wsr-%A_%a.err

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
SEED=${SEEDS[${SLURM_ARRAY_TASK_ID}]}

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

mapfile -t MATCHES < <(
  find models/sifra_formal/group_A -maxdepth 1 -type d \
    -name "A4-dawn-B50000-E30-S${SEED}-*" -printf '%T@ %p\n' \
    | sort -nr | cut -d' ' -f2-
)
if [[ ${#MATCHES[@]} -eq 0 ]]; then
  echo "No completed A4 directory found for seed ${SEED}" >&2
  exit 1
fi
OUT=${MATCHES[0]}

test -s "${OUT}/checkpoint.50000.pth.tar"
test -s "${OUT}/transferset.pickle"
test -s "${OUT}/queries.pickle"
"${PYTHON}" -m py_compile scripts/verify_baseline_wsr.py

echo "===== Backfilling DAWN WSR: seed=${SEED}, output=${OUT} ====="
"${PYTHON}" scripts/verify_baseline_wsr.py \
  --method dawn --model-dir "${OUT}" --budget 50000 \
  --seed "${SEED}" \
  --device-id 0 --batch-size 128 --num-workers 4 \
  --output "${OUT}/baseline_wsr.json"
test -s "${OUT}/baseline_wsr.json"
echo "===== DAWN WSR backfill completed: $(date) ====="
