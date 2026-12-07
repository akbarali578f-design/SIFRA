#!/bin/bash
#SBATCH --job-name=sifra_G6_fig
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-sifra-G6-%j.out
#SBATCH --error=slurm-sifra-G6-%j.err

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
SUMMARY=${ROOT}/results/sifra_formal_v3/group_G/group_G_final_v3_summary.json
OUT=${ROOT}/results/sifra_formal_v3/group_G/figures

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
echo "===== SIFRA formal G6 figures started: $(date) ====="
test -s "${SUMMARY}"
"${PYTHON}" -m py_compile scripts/plot_sifra_group_g.py
"${PYTHON}" scripts/plot_sifra_group_g.py --summary "${SUMMARY}" --out-dir "${OUT}"
test -s "${OUT}/figure_G1_cifar100_bpc6_attribution.pdf"
echo "===== SIFRA formal G6 figures completed: $(date) ====="
