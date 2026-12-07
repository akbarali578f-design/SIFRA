#!/bin/bash
#SBATCH --job-name=sifra_c10_victim
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-c10-victim-%j.out
#SBATCH --error=slurm-sifra-c10-victim-%j.err
# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail
PROJECT_DIR="${SIFRA_ROOT}"
PYTHON_BIN="${SIFRA_PYTHON:-python}"
OUT_DIR=${PROJECT_DIR}/models/victim/CIFAR10-vgg16_bn-native-formal-${SLURM_JOB_ID}
RUN_LOG=${PROJECT_DIR}/logs/run-sifra-c10-victim-${SLURM_JOB_ID}.log
mkdir -p "${OUT_DIR}"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
exec > >(tee -a "${RUN_LOG}") 2>&1
echo "===== Formal victim training started: $(date) ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Output: ${OUT_DIR}"
test -d "${SIFRA_DATA_ROOT}/cifar10/cifar-10-batches-py"
nvidia-smi
"${PYTHON_BIN}" -c \
  "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
"${PYTHON_BIN}" sifra/victim/train.py \
  CIFAR10 \
  vgg16_bn \
  --out_path "${OUT_DIR}" \
  --device_id 0 \
  --batch_size 64 \
  --epochs 100 \
  --num_workers 4 \
  --lr 0.01 \
  --momentum 0.5 \
  --lr_step 30 \
  --lr_gamma 0.5
test -s "${OUT_DIR}/checkpoint.pth.tar"
test -s "${OUT_DIR}/params.json"
"${PYTHON_BIN}" - "${OUT_DIR}/checkpoint.pth.tar" <<'PY'
import sys
import torch
path = sys.argv[1]
checkpoint = torch.load(path, map_location="cpu", weights_only=False)
print("checkpoint:", path)
print("epoch:", checkpoint.get("epoch"))
print("best_acc:", checkpoint.get("best_acc"))
print("state_dict entries:", len(checkpoint.get("state_dict", {})))
PY
echo "===== Generated files ====="
ls -lh "${OUT_DIR}"
echo "===== Formal victim training completed: $(date) ====="
