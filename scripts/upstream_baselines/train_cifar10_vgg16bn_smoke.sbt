#!/bin/bash
#SBATCH --job-name=sifra_c10_vgg_smoke
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-c10-vgg-smoke-%j.out
#SBATCH --error=slurm-sifra-c10-vgg-smoke-%j.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

PROJECT_DIR="${SIFRA_ROOT}"
LOG_DIR=${PROJECT_DIR}/logs
PYTHON_BIN="${SIFRA_PYTHON:-python}"

DATASET=CIFAR10
MODEL_ARCH=vgg16_bn
BATCH_SIZE=64
NUM_WORKERS=4
EPOCHS=1
TRAIN_SUBSET=1000

JOB_ID=${SLURM_JOB_ID}
NODE_NAME=$(hostname)
OUT_DIR=${PROJECT_DIR}/models/victim/CIFAR10-vgg16_bn-native-smoke-${JOB_ID}
RUN_LOG=${LOG_DIR}/run-sifra-c10-vgg-smoke-${JOB_ID}-${NODE_NAME}.log

mkdir -p "${LOG_DIR}" "${OUT_DIR}"

cd "${PROJECT_DIR}" || exit 1
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"

echo "===== Job started at: $(date) =====" | tee -a "${RUN_LOG}"
echo "===== Job ID: ${JOB_ID} =====" | tee -a "${RUN_LOG}"
echo "===== Node: ${NODE_NAME} =====" | tee -a "${RUN_LOG}"
echo "===== Dataset: ${DATASET} =====" | tee -a "${RUN_LOG}"
echo "===== Model: ${MODEL_ARCH} =====" | tee -a "${RUN_LOG}"
echo "===== Epochs: ${EPOCHS} =====" | tee -a "${RUN_LOG}"
echo "===== Train subset: ${TRAIN_SUBSET} =====" | tee -a "${RUN_LOG}"
echo "===== Output: ${OUT_DIR} =====" | tee -a "${RUN_LOG}"

echo "===== GPU information =====" | tee -a "${RUN_LOG}"
nvidia-smi | tee -a "${RUN_LOG}"

echo "===== Python environment =====" | tee -a "${RUN_LOG}"
"${PYTHON_BIN}" -c \
  "import torch, torchvision; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))" \
  | tee -a "${RUN_LOG}"

echo "===== Starting smoke training =====" | tee -a "${RUN_LOG}"

"${PYTHON_BIN}" sifra/victim/train.py \
  "${DATASET}" \
  "${MODEL_ARCH}" \
  --out_path "${OUT_DIR}" \
  --device_id 0 \
  --batch_size "${BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  --num_workers "${NUM_WORKERS}" \
  --train_subset "${TRAIN_SUBSET}" \
  --lr 0.01 \
  --momentum 0.5 \
  --lr_step 30 \
  --lr_gamma 0.5 \
  2>&1 | tee -a "${RUN_LOG}"

if [ ! -f "${OUT_DIR}/checkpoint.pth.tar" ]; then
  echo "[ERROR] checkpoint.pth.tar was not generated." | tee -a "${RUN_LOG}"
  exit 1
fi

if [ ! -f "${OUT_DIR}/params.json" ]; then
  echo "[ERROR] params.json was not generated." | tee -a "${RUN_LOG}"
  exit 1
fi

echo "===== Generated files =====" | tee -a "${RUN_LOG}"
ls -lh "${OUT_DIR}" | tee -a "${RUN_LOG}"

echo "===== Smoke training completed at: $(date) =====" | tee -a "${RUN_LOG}"
