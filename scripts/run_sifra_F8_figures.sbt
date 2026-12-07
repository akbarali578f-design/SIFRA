#!/bin/bash
#SBATCH --job-name=sifra_F8_fig
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-sifra-F8-%j.out
#SBATCH --error=slurm-sifra-F8-%j.err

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
CSV=${ROOT}/results/sifra_formal/group_F/group_F_runs.csv
OUT=${ROOT}/results/sifra_formal/group_F/figures

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
echo "===== SIFRA formal F8 figures started: $(date) ====="
test -s "${CSV}"
"${PYTHON}" -m py_compile scripts/plot_sifra_group_f.py
"${PYTHON}" scripts/plot_sifra_group_f.py --csv "${CSV}" --out-dir "${OUT}"
test -s "${OUT}/figure_F1_output_removal_robustness.pdf"
test -s "${OUT}/figure_F2_model_removal_robustness.pdf"
echo "===== SIFRA formal F8 figures completed: $(date) ====="
