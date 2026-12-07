#!/bin/bash
#SBATCH --job-name=sifra_r18_pbayes
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-r18-pbayes-%j.out
#SBATCH --error=slurm-sifra-r18-pbayes-%j.err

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
VICTIM_DIR=${PROJECT_DIR}/models/victim/CIFAR10-vgg16_bn-native-formal-201879

BUDGET=50000
TRAIN_EPOCHS=30
QUERY_BATCH_SIZE=32
TRAIN_BATCH_SIZE=32
SUBSTITUTE_ARCH=resnet18
SEED=42

OUT_DIR=${PROJECT_DIR}/models/extraction_arch/honeytunnel-vgg16-to-resnet18-pbayes-B${BUDGET}-seed${SEED}-${SLURM_JOB_ID}
RUN_LOG=${PROJECT_DIR}/logs/run-sifra-vgg16-to-resnet18-pbayes-${SLURM_JOB_ID}.log
RESNET18_CACHE=${HOME}/.cache/torch/hub/checkpoints/resnet18-5c106cde.pth

mkdir -p "${OUT_DIR}" "${PROJECT_DIR}/logs"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
export PYTHONHASHSEED="${SEED}"

exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== Neural Honeytrace ResNet-18 p-Bayes experiment started: $(date) ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Victim architecture: vgg16_bn"
echo "Substitute architecture: ${SUBSTITUTE_ARCH}"
echo "Attack: p-Bayes"
echo "Defense: honeytunnel"
echo "Budget: ${BUDGET}"
echo "Seed: ${SEED}"
echo "Victim: ${VICTIM_DIR}"
echo "Output: ${OUT_DIR}"

test -s "${VICTIM_DIR}/checkpoint.pth.tar"
test -s "${VICTIM_DIR}/params.json"
test -s "${PROJECT_DIR}/mix_dataset_cifar10.pt"
test -s "${RESNET18_CACHE}"

nvidia-smi
"${PYTHON_BIN}" -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

echo "===== Preflight: verify cached ResNet-18 weights ====="
"${PYTHON_BIN}" -c 'import os, torch; path=os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-5c106cde.pth"); state=torch.load(path, map_location="cpu", weights_only=False); print("cached ResNet-18 parameter blocks:", len(state))'

echo "===== Preflight: initialize ImageNet-pretrained ResNet-18 ====="
"${PYTHON_BIN}" -c 'import sys; from pathlib import Path; p=Path("sifra/adversary/transfer.py").resolve(); sys.path.insert(0, str(p.parent)); import wb_recover; from sifra.models import zoo; model=zoo.get_net("resnet18", "cifar", "imagenet", num_classes=10); print("ResNet-18 substitute initialization: OK"); del model'

DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;out_path:${OUT_DIR}"
RECOVER_ARGS="table_size:1000000;recover_norm:1;tolerance:0.01;concentration_factor:8.0;recover_proc:5"

echo "===== Stage 1: construct p-Bayes recovered transfer set ====="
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
  --defense_aware 1 \
  --recover_args "${RECOVER_ARGS}" \
  --quantize 0 \
  --train_transform 0

test -s "${OUT_DIR}/transferset.pickle"
test -s "${OUT_DIR}/params_transfer.json"
test -s "${OUT_DIR}/recover_table.pickle"

echo "===== Stage 2: train ResNet-18 substitute for ${TRAIN_EPOCHS} epochs ====="
"${PYTHON_BIN}" sifra/adversary/train.py \
  "${OUT_DIR}" \
  "${SUBSTITUTE_ARCH}" \
  CIFAR10 \
  --budgets "${BUDGET}" \
  --device_id 0 \
  --batch_size "${TRAIN_BATCH_SIZE}" \
  --epochs "${TRAIN_EPOCHS}" \
  --num_workers 4 \
  --lr 0.1 \
  --momentum 0.5 \
  --lr_step 10 \
  --lr_gamma 0.5 \
  --pretrained imagenet \
  --vic_dir "${VICTIM_DIR}" \
  --semitrainweight 0.0 \
  --semidataset TinyImageNet200 \
  --queryset TinyImageNet200

CHECKPOINT=${OUT_DIR}/checkpoint.${BUDGET}.pth.tar
TRANSFER_SET=${OUT_DIR}/transferset.pickle
test -s "${CHECKPOINT}"
test -s "${OUT_DIR}/params_train.json"

echo "===== Validate generated artifacts ====="
"${PYTHON_BIN}" -c 'import sys, torch; checkpoint=torch.load(sys.argv[1], map_location="cpu", weights_only=False); transfer=torch.load(sys.argv[2], map_location="cpu", weights_only=False); print("checkpoint:", sys.argv[1]); print("checkpoint epoch:", checkpoint.get("epoch")); print("substitute best_acc:", checkpoint.get("best_acc")); print("state_dict entries:", len(checkpoint.get("state_dict", {}))); print("transfer samples:", len(transfer)); assert len(transfer)==50000' "${CHECKPOINT}" "${TRANSFER_SET}"

echo "===== Generated files ====="
find "${OUT_DIR}" -maxdepth 1 -type f -printf "%f: %s bytes\n" | sort

echo "===== Neural Honeytrace ResNet-18 p-Bayes experiment completed: $(date) ====="
