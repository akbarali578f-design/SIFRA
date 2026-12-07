#!/bin/bash
#SBATCH --job-name=sifra_qset_resume
#SBATCH --array=0-3%4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-qset-resume-%A_%a.out
#SBATCH --error=slurm-sifra-qset-resume-%A_%a.err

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

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    QUERYSET=CIFAR10
    ATTACK=naive
    SOURCE_TASK=0
    ;;
  1)
    QUERYSET=CIFAR10
    ATTACK=top1
    SOURCE_TASK=1
    ;;
  2)
    QUERYSET=CIFAR100
    ATTACK=naive
    SOURCE_TASK=2
    ;;
  3)
    QUERYSET=CIFAR100
    ATTACK=top1
    SOURCE_TASK=3
    ;;
  *)
    echo "Unknown array task: ${SLURM_ARRAY_TASK_ID}"
    exit 2
    ;;
esac

MODEL_DIR=${PROJECT_DIR}/models/extraction_queryset/honeytunnel-${QUERYSET}-${ATTACK}-B50000-seed42-206259_${SOURCE_TASK}
RUN_LOG=${PROJECT_DIR}/logs/run-sifra-qset-resume-${QUERYSET}-${ATTACK}-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log

cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/logs"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
export PYTHONHASHSEED=42
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== Query-set training resume started: $(date) ====="
echo "Array job: ${SLURM_ARRAY_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Query dataset: ${QUERYSET}"
echo "Attack: ${ATTACK}"
echo "Existing model directory: ${MODEL_DIR}"

test -s "${MODEL_DIR}/transferset.pickle"
test -s "${MODEL_DIR}/params_transfer.json"
test -s "${VICTIM_DIR}/checkpoint.pth.tar"

echo "===== Verify transfer set after PyTorch compatibility fix ====="
"${PYTHON_BIN}" -c 'import sys, torch; transfer=torch.load(sys.argv[1], map_location="cpu", weights_only=False); print("transfer samples:", len(transfer)); print("first label shape:", tuple(transfer[0][1].shape)); assert len(transfer)==50000' "${MODEL_DIR}/transferset.pickle"

echo "===== Train VGG16-BN substitute for 30 epochs ====="
"${PYTHON_BIN}" sifra/adversary/train.py \
  "${MODEL_DIR}" \
  vgg16_bn \
  CIFAR10 \
  --budgets "${BUDGET}" \
  --device_id 0 \
  --batch_size 32 \
  --epochs 30 \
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

CHECKPOINT=${MODEL_DIR}/checkpoint.${BUDGET}.pth.tar
test -s "${CHECKPOINT}"
test -s "${MODEL_DIR}/params_train.json"

echo "===== Validate resumed artifacts ====="
"${PYTHON_BIN}" -c 'import sys, torch; checkpoint=torch.load(sys.argv[1], map_location="cpu", weights_only=False); print("checkpoint:", sys.argv[1]); print("checkpoint epoch:", checkpoint.get("epoch")); print("substitute best_acc:", checkpoint.get("best_acc")); print("state_dict entries:", len(checkpoint.get("state_dict", {})))' "${CHECKPOINT}"

echo "===== Query-set training resume completed: $(date) ====="
