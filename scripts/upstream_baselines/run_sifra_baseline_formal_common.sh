#!/bin/bash

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <query-budget>"
  exit 2
fi

BUDGET=$1
case "${BUDGET}" in
  5000|10000|20000|40000) ;;
  *) echo "Unsupported query budget: ${BUDGET}"; exit 2 ;;
esac

PROJECT_DIR="${SIFRA_ROOT}"
PYTHON_BIN="${SIFRA_PYTHON:-python}"
VICTIM_DIR=${PROJECT_DIR}/models/victim/CIFAR10-vgg16_bn-native-formal-201879
OUT_DIR=${PROJECT_DIR}/models/extraction_formal/honeytunnel-B${BUDGET}-${SLURM_JOB_ID}
RUN_LOG=${PROJECT_DIR}/logs/run-sifra-honey-B${BUDGET}-${SLURM_JOB_ID}.log

QUERY_BATCH_SIZE=32
TRAIN_BATCH_SIZE=32
TRAIN_EPOCHS=30

mkdir -p "${OUT_DIR}" "${PROJECT_DIR}/logs"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
export PYTHONHASHSEED=42

exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== HoneyTunnel B${BUDGET} formal run started: $(date) ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Victim: ${VICTIM_DIR}"
echo "Output: ${OUT_DIR}"
echo "Budget: ${BUDGET}"
echo "Substitute epochs: ${TRAIN_EPOCHS}"
echo "Seed: 42 (sifra.config.DEFAULT_SEED)"

test -s "${VICTIM_DIR}/checkpoint.pth.tar"
test -s "${VICTIM_DIR}/params.json"
test -s "${PROJECT_DIR}/mix_dataset_cifar10.pt"

nvidia-smi
"${PYTHON_BIN}" -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

echo "===== Preflight: verify ImageNet-pretrained VGG16-BN is available ====="
"${PYTHON_BIN}" -c 'from sifra.models import zoo; model=zoo.get_net("vgg16_bn", "cifar", "imagenet", num_classes=10); print("pretrained substitute initialization: OK"); del model'

DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;out_path:${OUT_DIR}"

echo "===== Stage 1: construct ${BUDGET}-query HoneyTunnel transfer set ====="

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

test -s "${OUT_DIR}/transferset.pickle"
test -s "${OUT_DIR}/params_transfer.json"

echo "===== Stage 2: train ImageNet-pretrained substitute for 30 epochs ====="

"${PYTHON_BIN}" sifra/adversary/train.py \
  "${OUT_DIR}" \
  vgg16_bn \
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

"${PYTHON_BIN}" -c 'import sys, torch; checkpoint=torch.load(sys.argv[1], map_location="cpu", weights_only=False); transfer=torch.load(sys.argv[2], map_location="cpu", weights_only=False); expected=int(sys.argv[3]); print("checkpoint:", sys.argv[1]); print("checkpoint epoch:", checkpoint.get("epoch")); print("substitute best_acc:", checkpoint.get("best_acc")); print("state_dict entries:", len(checkpoint.get("state_dict", {}))); print("transfer samples:", len(transfer)); print("first label shape:", tuple(transfer[0][1].shape)); assert len(transfer) == expected, f"Expected {expected} transfer samples, got {len(transfer)}"' "${CHECKPOINT}" "${TRANSFER_SET}" "${BUDGET}"

echo "===== Generated files ====="
find "${OUT_DIR}" -maxdepth 1 -type f -printf "%f: %s bytes\n" | sort

echo "===== HoneyTunnel B${BUDGET} formal run completed: $(date) ====="
