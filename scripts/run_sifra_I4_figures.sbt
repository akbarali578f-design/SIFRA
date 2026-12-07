#!/bin/bash
#SBATCH --job-name=sifra_I4_fig
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-sifra-I4-%j.out
#SBATCH --error=slurm-sifra-I4-%j.err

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
SUMMARY=${ROOT}/results/sifra_formal/group_I_v2/group_I_v2_summary.json
OUT=${ROOT}/results/sifra_formal/group_I_v2/figures

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
echo "===== SIFRA formal I4 figures started: $(date) ====="
test -s "${SUMMARY}"
"${PYTHON}" -m py_compile scripts/plot_sifra_group_i.py
"${PYTHON}" scripts/plot_sifra_group_i.py --summary "${SUMMARY}" --out-dir "${OUT}"
test -s "${OUT}/figure_I1_resnet50_cifar100_attribution.pdf"
echo "===== SIFRA formal I4 figures completed: $(date) ====="
