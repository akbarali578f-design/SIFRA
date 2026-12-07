#!/bin/bash
#SBATCH --job-name=sifra_extract_smoke
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-extract-smoke-%j.out
#SBATCH --error=slurm-sifra-extract-smoke-%j.err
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
VICTIM_DIR=${PROJECT_DIR}/models/victim/CIFAR10-vgg16_bn-native-smoke-201691
OUT_DIR=${PROJECT_DIR}/models/extraction_smoke/honeytunnel-${SLURM_JOB_ID}
RUN_LOG=${PROJECT_DIR}/logs/run-sifra-extract-smoke-${SLURM_JOB_ID}.log
BUDGET=128
QUERY_BATCH_SIZE=8
TRAIN_BATCH_SIZE=32
TRAIN_EPOCHS=1
mkdir -p "${OUT_DIR}"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
exec > >(tee -a "${RUN_LOG}") 2>&1
echo "===== Job started: $(date) ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Victim: ${VICTIM_DIR}"
echo "Output: ${OUT_DIR}"
echo "Budget: ${BUDGET}"
test -f "${VICTIM_DIR}/checkpoint.pth.tar"
test -f "${VICTIM_DIR}/params.json"
test -f "${PROJECT_DIR}/mix_dataset_cifar10.pt"
nvidia-smi
"${PYTHON_BIN}" -c \
  "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:0;out_path:${OUT_DIR}"
echo "===== Stage 1: construct protected transfer set ====="
"${PYTHON_BIN}" sifra/adversary/transfer.py \
  random \
  "${VICTIM_DIR}" \
  honeytunnel \
  "${DEFENSE_ARGS}" \
  --out_dir "${OUT_DIR}" \
  --budget "${BUDGET}" \
  --nqueries "${BUDGET}" \
  --qpi 1 \
  --queryset TinyImageNet200 \
  --batch_size "${QUERY_BATCH_SIZE}" \
  --device_id 0 \
  --nworkers 4 \
  --hardlabel 0 \
  --defense_aware 0 \
  --quantize 0 \
  --train_transform 0
test -f "${OUT_DIR}/transferset.pickle"
test -f "${OUT_DIR}/params_transfer.json"
echo "===== Stage 2: train substitute model ====="
"${PYTHON_BIN}" sifra/adversary/train.py \
  "${OUT_DIR}" \
  vgg16_bn \
  CIFAR10 \
  --budgets "${BUDGET}" \
  --device_id 0 \
  --batch_size "${TRAIN_BATCH_SIZE}" \
  --epochs "${TRAIN_EPOCHS}" \
  --num_workers 4 \
  --lr 0.01 \
  --momentum 0.5 \
  --lr_step 30 \
  --lr_gamma 0.5 \
  --vic_dir "${VICTIM_DIR}" \
  --semitrainweight 0.0 \
  --queryset TinyImageNet200
echo "===== Generated files ====="
find "${OUT_DIR}" -maxdepth 2 -type f -printf "%p %k KB\n" | sort
if ! find "${OUT_DIR}" -maxdepth 1 -type f -name "checkpoint*.pth.tar" | grep -q .; then
  echo "[ERROR] Substitute checkpoint was not generated."
  exit 1
fi
echo "===== End-to-end HoneyTunnel smoke test completed: $(date) ====="
