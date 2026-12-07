#!/bin/bash
#SBATCH --job-name=sifra_G5_sum
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=slurm-sifra-G5-%j.out
#SBATCH --error=slurm-sifra-G5-%j.err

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
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
echo "===== SIFRA formal G5 summary started: $(date) ====="
"${PYTHON}" scripts/summarize_sifra_groups_gh.py \
  --group G --model-root "${ROOT}/models/sifra_formal/group_G" \
  --result-root "${ROOT}/results/sifra_formal/group_G"
test -s "${ROOT}/results/sifra_formal/group_G/group_G_runs.csv"
test -s "${ROOT}/results/sifra_formal/group_G/group_G_summary.json"
echo "===== SIFRA formal G5 summary completed: $(date) ====="
