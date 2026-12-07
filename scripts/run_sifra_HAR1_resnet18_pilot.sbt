#!/bin/bash
# Three development configurations, all on seed 7. Select before multi-seed runs.
#SBATCH --job-name=sifra_HAR1
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-HAR1-%A_%a.out
#SBATCH --error=slurm-sifra-HAR1-%A_%a.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

ROOT="${SIFRA_ROOT}"
BITS_PER_CLASS=(2 2 3)
MIX_STRENGTH=(0.20 0.30 0.20)
TASK=${SLURM_ARRAY_TASK_ID}

exec bash ${ROOT}/scripts/run_sifra_group_h_ar_common.sh \
  "${BITS_PER_CLASS[${TASK}]}" "${MIX_STRENGTH[${TASK}]}" 7
