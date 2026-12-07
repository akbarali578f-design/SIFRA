#!/bin/bash
#SBATCH --job-name=sifra_adapt4
#SBATCH --array=0-3%4
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-adapt4-%A_%a.out
#SBATCH --error=slurm-sifra-adapt4-%A_%a.err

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
SEED=42

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    ATTACK=top1
    HARDLABEL=1
    SEMI_WEIGHT=0.0
    TRAIN_TRANSFORM=0
    QPI=1
    DEFENSE_AWARE=0
    ;;
  1)
    ATTACK=s4l
    HARDLABEL=0
    SEMI_WEIGHT=1.0
    TRAIN_TRANSFORM=0
    QPI=1
    DEFENSE_AWARE=0
    ;;
  2)
    ATTACK=smoothing
    HARDLABEL=0
    SEMI_WEIGHT=0.0
    TRAIN_TRANSFORM=1
    QPI=3
    DEFENSE_AWARE=0
    ;;
  3)
    ATTACK=pbayes
    HARDLABEL=0
    SEMI_WEIGHT=0.0
    TRAIN_TRANSFORM=0
    QPI=1
    DEFENSE_AWARE=1
    ;;
  *)
    echo "Unknown array task: ${SLURM_ARRAY_TASK_ID}"
    exit 2
    ;;
esac

RUN_ID=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
OUT_DIR=${PROJECT_DIR}/models/extraction_adaptive/honeytunnel-${ATTACK}-B${BUDGET}-seed${SEED}-${RUN_ID}
RUN_LOG=${PROJECT_DIR}/logs/run-sifra-honeytunnel-${ATTACK}-B${BUDGET}-${RUN_ID}.log

mkdir -p "${OUT_DIR}" "${PROJECT_DIR}/logs"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
export PYTHONHASHSEED="${SEED}"

exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== Neural Honeytrace adaptive experiment started: $(date) ====="
echo "Array job: ${SLURM_ARRAY_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: $(hostname)"
echo "Attack: ${ATTACK}"
echo "Defense: honeytunnel"
echo "Budget: ${BUDGET} unique images"
echo "Queries per image: ${QPI}"
echo "Hard-label extraction: ${HARDLABEL}"
echo "Defense-aware recovery: ${DEFENSE_AWARE}"
echo "S4L weight: ${SEMI_WEIGHT}"
echo "Seed: ${SEED}"
echo "Victim: ${VICTIM_DIR}"
echo "Output: ${OUT_DIR}"

test -s "${VICTIM_DIR}/checkpoint.pth.tar"
test -s "${VICTIM_DIR}/params.json"
test -s "${PROJECT_DIR}/mix_dataset_cifar10.pt"

nvidia-smi
"${PYTHON_BIN}" -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

echo "===== Preflight: verify imports and pretrained substitute ====="
"${PYTHON_BIN}" -c 'import sys; from pathlib import Path; p=Path("sifra/adversary/transfer.py").resolve(); sys.path.insert(0, str(p.parent)); import wb_recover; from sifra.models import zoo; model=zoo.get_net("vgg16_bn", "cifar", "imagenet", num_classes=10); print("adaptive preflight: OK"); del model'

DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;out_path:${OUT_DIR}"

TRANSFER_ARGS=(
  random
  "${VICTIM_DIR}"
  honeytunnel
  "${DEFENSE_ARGS}"
  --out_dir "${OUT_DIR}"
  --budget "${BUDGET}"
  --nqueries "${BUDGET}"
  --qpi "${QPI}"
  --queryset TinyImageNet200
  --batch_size "${QUERY_BATCH_SIZE}"
  --device_id 0
  --nworkers 4
  --hardlabel "${HARDLABEL}"
  --defense_aware "${DEFENSE_AWARE}"
  --quantize 0
  --train_transform "${TRAIN_TRANSFORM}"
)

if [[ "${DEFENSE_AWARE}" == "1" ]]; then
  RECOVER_ARGS="table_size:1000000;recover_norm:1;tolerance:0.01;concentration_factor:8.0;recover_proc:5"
  TRANSFER_ARGS+=(--recover_args "${RECOVER_ARGS}")
fi

echo "===== Stage 1: construct adaptive transfer set ====="
"${PYTHON_BIN}" sifra/adversary/transfer.py "${TRANSFER_ARGS[@]}"

test -s "${OUT_DIR}/transferset.pickle"
test -s "${OUT_DIR}/params_transfer.json"

echo "===== Stage 2: train substitute for ${TRAIN_EPOCHS} epochs ====="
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
  --semitrainweight "${SEMI_WEIGHT}" \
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

echo "===== Neural Honeytrace adaptive experiment completed: $(date) ====="
