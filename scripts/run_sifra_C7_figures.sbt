#!/bin/bash
#SBATCH --job-name=sifra_C7_fig
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-sifra-C7-%j.out
#SBATCH --error=slurm-sifra-C7-%j.err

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
CSV=${ROOT}/results/sifra_formal/group_C/group_C_runs.csv
OUT=${ROOT}/results/sifra_formal/group_C/figures

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
echo "===== SIFRA formal C7 figures started: $(date) ====="
test -s "${CSV}"
"${PYTHON}" -m py_compile scripts/plot_sifra_group_c.py
"${PYTHON}" scripts/plot_sifra_group_c.py --csv "${CSV}" --out-dir "${OUT}"
test -s "${OUT}/figure_C1_attack_utility_tradeoff.pdf"
echo "===== SIFRA formal C7 figures completed: $(date) ====="
