#!/bin/bash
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
CONFIG=${SIFRA_JK_CONFIG:-${ROOT}/scripts/jk_config.json}
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
mkdir -p logs results/sifra_formal/group_J results/sifra_formal/group_K
RUNNER=${ROOT}/scripts/sifra_jk.py
"${PYTHON}" -m py_compile "${RUNNER}"

TASK=${1:?Expected prepare, J, Kraw, Khoney, Jsummary or Ksummary}
echo "===== SIFRA ${TASK} started: $(date) ====="
if [[ "${TASK}" == "prepare" ]]; then
  "${PYTHON}" "${RUNNER}" preflight --config "${CONFIG}"
  "${PYTHON}" "${RUNNER}" prepare --config "${CONFIG}"
elif [[ "${TASK}" == "Jsummary" || "${TASK}" == "Ksummary" ]]; then
  "${PYTHON}" "${RUNNER}" summary --config "${CONFIG}" --group "${TASK:0:1}"
else
  SEEDS=(7 42 123)
  INDEX=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
  nvidia-smi
  if [[ "${TASK}" == "J" ]]; then
    [[ "${INDEX}" -ge 0 && "${INDEX}" -le 5 ]]
    SEED=${SEEDS[$((INDEX / 2))]}
    SOURCES=(tiny_train_unused tiny_val_unused)
    SOURCE=${SOURCES[$((INDEX % 2))]}
    for MODE in raw sifra; do
      "${PYTHON}" "${RUNNER}" verify-j --config "${CONFIG}" \
        --seed "${SEED}" --source "${SOURCE}" --mode "${MODE}"
    done
  elif [[ "${TASK}" == "Kraw" || "${TASK}" == "Khoney" ]]; then
    [[ "${INDEX}" -ge 0 && "${INDEX}" -le 2 ]]
    SEED=${SEEDS[${INDEX}]}
    if [[ "${TASK}" == "Kraw" ]]; then
      MODES=(raw raw_sifra)
    else
      MODES=(honey honey_sifra)
    fi
    for MODE in "${MODES[@]}"; do
      "${PYTHON}" "${RUNNER}" train-k --config "${CONFIG}" --seed "${SEED}" --mode "${MODE}"
      for SOURCE in tiny_train_unused tiny_val_unused; do
        "${PYTHON}" "${RUNNER}" verify-k --config "${CONFIG}" \
          --seed "${SEED}" --source "${SOURCE}" --mode "${MODE}"
      done
    done
  else
    echo "Unknown task: ${TASK}" >&2
    exit 2
  fi
fi
echo "===== SIFRA ${TASK} completed: $(date) ====="
