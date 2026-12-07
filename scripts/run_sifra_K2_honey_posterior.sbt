#!/bin/bash
#SBATCH --job-name=sifra_K2_honey
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-K2-%A_%a.out
#SBATCH --error=slurm-sifra-K2-%A_%a.err
# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail
exec bash "${SIFRA_ROOT}/scripts/run_sifra_jk_common.sh" Khoney
