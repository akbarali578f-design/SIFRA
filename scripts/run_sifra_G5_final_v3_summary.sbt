#!/bin/bash
# Aggregate the final Group G table: original G1/G3, selected v3 G2/G4, and controls.
#SBATCH --job-name=sifra_G5_v3
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=slurm-sifra-G5-v3-%j.out
#SBATCH --error=slurm-sifra-G5-v3-%j.err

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

echo "===== SIFRA final Group G v3 summary started: $(date) ====="
"${PYTHON}" scripts/summarize_sifra_group_g_v3.py \
  --legacy-root "${ROOT}/models/sifra_formal/group_G" \
  --v3-root "${ROOT}/models/sifra_formal_v3/group_G" \
  --control-root "${ROOT}/models/sifra_formal_v3/group_G_control_reverify" \
  --result-root "${ROOT}/results/sifra_formal_v3/group_G"
test -s "${ROOT}/results/sifra_formal_v3/group_G/group_G_final_v3_runs.csv"
test -s "${ROOT}/results/sifra_formal_v3/group_G/group_G_final_v3_summary.json"
echo "===== SIFRA final Group G v3 summary completed: $(date) ====="
