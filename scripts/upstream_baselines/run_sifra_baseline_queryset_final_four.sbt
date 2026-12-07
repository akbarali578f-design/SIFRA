#!/bin/bash
#SBATCH --job-name=sifra_qset4
#SBATCH --array=0-3%4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-qset4-%A_%a.out
#SBATCH --error=slurm-sifra-qset4-%A_%a.err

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
    QUERYSET=CIFAR10
    ATTACK=naive
    HARDLABEL=0
    ;;
  1)
    QUERYSET=CIFAR10
    ATTACK=top1
    HARDLABEL=1
    ;;
  2)
    QUERYSET=CIFAR100
    ATTACK=naive
    HARDLABEL=0
    ;;
  3)
    QUERYSET=CIFAR100
    ATTACK=top1
    HARDLABEL=1
    ;;
  *)
    echo "Unknown array task: ${SLURM_ARRAY_TASK_ID}"
    exit 2
    ;;
esac

RUN_ID=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
OUT_DIR=${PROJECT_DIR}/models/extraction_queryset/honeytunnel-${QUERYSET}-${ATTACK}-B${BUDGET}-seed${SEED}-${RUN_ID}
RUN_LOG=${PROJECT_DIR}/logs/run-sifra-qset-${QUERYSET}-${ATTACK}-${RUN_ID}.log

mkdir -p "${OUT_DIR}" "${PROJECT_DIR}/logs"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
export PYTHONHASHSEED="${SEED}"

exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== Neural Honeytrace query-set experiment started: $(date) ====="
echo "Array job: ${SLURM_ARRAY_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: $(hostname)"
echo "Target dataset: CIFAR10"
echo "Query dataset: ${QUERYSET}"
echo "Attack: ${ATTACK}"
echo "Defense: honeytunnel"
echo "Budget: ${BUDGET}"
echo "Hard-label extraction: ${HARDLABEL}"
echo "Seed: ${SEED}"
echo "Victim: ${VICTIM_DIR}"
echo "Output: ${OUT_DIR}"

test -s "${VICTIM_DIR}/checkpoint.pth.tar"
test -s "${VICTIM_DIR}/params.json"
test -s "${PROJECT_DIR}/mix_dataset_cifar10.pt"

nvidia-smi
"${PYTHON_BIN}" -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

echo "===== Preflight: verify query dataset and substitute model ====="
"${PYTHON_BIN}" -c 'import sys; from sifra import datasets; from sifra.models import zoo; name=sys.argv[1]; transform=datasets.modelfamily_to_transforms[datasets.dataset_to_modelfamily[name]]["test"]; dataset=datasets.__dict__[name](train=True, transform=transform); assert len(dataset)>=50000, f"{name} has only {len(dataset)} samples"; model=zoo.get_net("vgg16_bn", "cifar", "imagenet", num_classes=10); print("query dataset:", name, "samples:", len(dataset)); print("query-set preflight: OK"); del model' "${QUERYSET}"

DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;out_path:${OUT_DIR}"

echo "===== Stage 1: construct ${QUERYSET} ${ATTACK} transfer set ====="
"${PYTHON_BIN}" sifra/adversary/transfer.py \
  random \
  "${VICTIM_DIR}" \
  honeytunnel \
  "${DEFENSE_ARGS}" \
  --out_dir "${OUT_DIR}" \
  --budget "${BUDGET}" \
  --nqueries "${BUDGET}" \
  --qpi 1 \
  --queryset "${QUERYSET}" \
  --batch_size "${QUERY_BATCH_SIZE}" \
  --device_id 0 \
  --nworkers 4 \
  --hardlabel "${HARDLABEL}" \
  --defense_aware 0 \
  --quantize 0 \
  --train_transform 0

test -s "${OUT_DIR}/transferset.pickle"
test -s "${OUT_DIR}/params_transfer.json"

echo "===== Stage 2: train VGG16-BN substitute for ${TRAIN_EPOCHS} epochs ====="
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
  --semidataset "${QUERYSET}" \
  --queryset "${QUERYSET}"

CHECKPOINT=${OUT_DIR}/checkpoint.${BUDGET}.pth.tar
TRANSFER_SET=${OUT_DIR}/transferset.pickle
test -s "${CHECKPOINT}"
test -s "${OUT_DIR}/params_train.json"

echo "===== Validate generated artifacts ====="
"${PYTHON_BIN}" -c 'import sys, torch; checkpoint=torch.load(sys.argv[1], map_location="cpu", weights_only=False); transfer=torch.load(sys.argv[2], map_location="cpu", weights_only=False); expected=int(sys.argv[3]); print("checkpoint:", sys.argv[1]); print("checkpoint epoch:", checkpoint.get("epoch")); print("substitute best_acc:", checkpoint.get("best_acc")); print("state_dict entries:", len(checkpoint.get("state_dict", {}))); print("transfer samples:", len(transfer)); assert len(transfer)==expected' "${CHECKPOINT}" "${TRANSFER_SET}" "${BUDGET}"

echo "===== Generated files ====="
find "${OUT_DIR}" -maxdepth 1 -type f -printf "%f: %s bytes\n" | sort

echo "===== Neural Honeytrace query-set experiment completed: $(date) ====="
