#!/bin/bash
#SBATCH --job-name=sifra_H3_fig
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-sifra-H3-%j.out
#SBATCH --error=slurm-sifra-H3-%j.err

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
GROUP=${ROOT}/models/sifra_formal/group_H
OUT=${ROOT}/results/sifra_formal/group_H/figures

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
echo "===== SIFRA formal H3 figures started: $(date) ====="
test -d "${GROUP}"
"${PYTHON}" -m py_compile scripts/plot_sifra_group_h.py
"${PYTHON}" scripts/plot_sifra_group_h.py --group-root "${GROUP}" --out-dir "${OUT}"
test -s "${OUT}/figure_H1_cross_architecture_boundary.pdf"
echo "===== SIFRA formal H3 figures completed: $(date) ====="
