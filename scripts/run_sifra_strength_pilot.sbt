#!/bin/bash
#SBATCH --job-name=sifra_strength
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-strength-%j.out
#SBATCH --error=slurm-sifra-strength-%j.err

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
OUT=${ROOT}/results/sifra_strength-${SLURM_JOB_ID}
mkdir -p "${ROOT}/logs" "${OUT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
echo "===== SIFRA strength pilot started: $(date) ====="
nvidia-smi
"${PYTHON}" scripts/sifra_innovation_pilot.py strength --out-dir "${OUT}"
echo "===== SIFRA strength pilot completed: $(date) ====="
