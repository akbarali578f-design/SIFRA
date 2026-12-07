#!/bin/bash
#SBATCH --job-name=sifra_next4
#SBATCH --array=0-3%4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-next4-%A_%a.out
#SBATCH --error=slurm-sifra-next4-%A_%a.err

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
TRAIN_EPOCHS=30
QUERY_BATCH_SIZE=32
TRAIN_BATCH_SIZE=32

# Tasks 0-2 complete the matched No Defense budget curve. Task 3 checks
# whether the lower 40k HoneyTunnel WSR persists under another random seed.
case "${SLURM_ARRAY_TASK_ID}" in
  0) DEFENSE=none;        BUDGET=5000;  SEED=42  ;;
  1) DEFENSE=none;        BUDGET=20000; SEED=42  ;;
  2) DEFENSE=none;        BUDGET=40000; SEED=42  ;;
  3) DEFENSE=honeytunnel; BUDGET=40000; SEED=123 ;;
  *) echo "Unknown array task: ${SLURM_ARRAY_TASK_ID}"; exit 2 ;;
esac

if [[ "${DEFENSE}" == "none" ]]; then
  LABEL=nodefense
  STRATEGY=none
else
  LABEL=honeytunnel
  STRATEGY=honeytunnel
fi

RUN_ID=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
OUT_DIR=${PROJECT_DIR}/models/extraction_formal/${LABEL}-B${BUDGET}-seed${SEED}-${RUN_ID}
RUN_LOG=${PROJECT_DIR}/logs/run-sifra-${LABEL}-B${BUDGET}-seed${SEED}-${RUN_ID}.log

mkdir -p "${OUT_DIR}" "${PROJECT_DIR}/logs"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
export PYTHONHASHSEED="${SEED}"

exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== SIFRA matched experiment started: $(date) ====="
echo "Array job: ${SLURM_ARRAY_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: $(hostname)"
echo "Defense: ${DEFENSE}"
echo "Budget: ${BUDGET}"
echo "Seed: ${SEED}"
echo "Victim: ${VICTIM_DIR}"
echo "Output: ${OUT_DIR}"

test -s "${VICTIM_DIR}/checkpoint.pth.tar"
test -s "${VICTIM_DIR}/params.json"
if [[ "${DEFENSE}" == "honeytunnel" ]]; then
  test -s "${PROJECT_DIR}/mix_dataset_cifar10.pt"
fi

nvidia-smi
"${PYTHON_BIN}" -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

echo "===== Preflight: verify ImageNet-pretrained VGG16-BN ====="
"${PYTHON_BIN}" -c 'from sifra.models import zoo; model=zoo.get_net("vgg16_bn", "cifar", "imagenet", num_classes=10); print("pretrained substitute initialization: OK"); del model'

if [[ "${DEFENSE}" == "none" ]]; then
  DEFENSE_ARGS="out_path:${OUT_DIR}"
else
  DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;out_path:${OUT_DIR}"
fi

# Run a project entry point with an isolated seed without editing config.py.
run_seeded_script() {
  local script=$1
  shift
  "${PYTHON_BIN}" -c 'import runpy, sys; from pathlib import Path; import sifra.config as cfg; seed=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); cfg.DEFAULT_SEED=seed; sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' "${SEED}" "${script}" "$@"
}

echo "===== Stage 1: construct B${BUDGET} transfer set (${DEFENSE}) ====="

run_seeded_script sifra/adversary/transfer.py \
  random \
  "${VICTIM_DIR}" \
  "${STRATEGY}" \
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

echo "===== Stage 2: train substitute for ${TRAIN_EPOCHS} epochs ====="

run_seeded_script sifra/adversary/train.py \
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

echo "===== SIFRA matched experiment completed: $(date) ====="
