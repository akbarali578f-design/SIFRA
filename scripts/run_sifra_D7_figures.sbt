#!/bin/bash
#SBATCH --job-name=sifra_D7_fig
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-sifra-D7-%j.out
#SBATCH --error=slurm-sifra-D7-%j.err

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
SUMMARY=${ROOT}/results/sifra_formal/group_D/group_D_summary.json
OUT=${ROOT}/results/sifra_formal/group_D/figures

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
echo "===== SIFRA formal D7 figures started: $(date) ====="
test -s "${SUMMARY}"
"${PYTHON}" -m py_compile scripts/plot_sifra_group_d.py
"${PYTHON}" scripts/plot_sifra_group_d.py --summary "${SUMMARY}" --out-dir "${OUT}"
test -s "${OUT}/figure_D1_candidate_scale_attribution.pdf"
test -s "${OUT}/figure_D2_unencoded_false_accept.pdf"
echo "===== SIFRA formal D7 figures completed: $(date) ====="
