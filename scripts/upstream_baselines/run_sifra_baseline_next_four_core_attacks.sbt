#!/bin/bash
#SBATCH --job-name=sifra_core4
#SBATCH --array=0-3%4
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-core4-%A_%a.out
#SBATCH --error=slurm-sifra-core4-%A_%a.err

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
SHADOW_PATH=${PROJECT_DIR}/models/victim/CIFAR10-alexnet-shadow

BUDGET=50000
TRAIN_EPOCHS=30
QUERY_BATCH_SIZE=32
TRAIN_BATCH_SIZE=32
SEED=42

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    QUERY_POLICY=random
    ATTACK=ddae
    HARDLABEL=0
    DEFENSE_AWARE=1
    ;;
  1)
    QUERY_POLICY=jbtr3
    ATTACK=naive
    HARDLABEL=0
    DEFENSE_AWARE=0
    ;;
  2)
    QUERY_POLICY=jbtr3
    ATTACK=top1
    HARDLABEL=1
    DEFENSE_AWARE=0
    ;;
  3)
    QUERY_POLICY=jbtr3
    ATTACK=pbayes
    HARDLABEL=0
    DEFENSE_AWARE=1
    ;;
  *)
    echo "Unknown array task: ${SLURM_ARRAY_TASK_ID}"
    exit 2
    ;;
esac

RUN_ID=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
OUT_DIR=${PROJECT_DIR}/models/extraction_core/honeytunnel-${QUERY_POLICY}-${ATTACK}-B${BUDGET}-seed${SEED}-${RUN_ID}
RUN_LOG=${PROJECT_DIR}/logs/run-sifra-honeytunnel-${QUERY_POLICY}-${ATTACK}-${RUN_ID}.log

mkdir -p "${OUT_DIR}" "${PROJECT_DIR}/logs"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
export PYTHONHASHSEED="${SEED}"

exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== Neural Honeytrace core attack started: $(date) ====="
echo "Array job: ${SLURM_ARRAY_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: $(hostname)"
echo "Query policy: ${QUERY_POLICY}"
echo "Attack: ${ATTACK}"
echo "Defense: honeytunnel"
echo "Budget: ${BUDGET}"
echo "Hard-label extraction: ${HARDLABEL}"
echo "Defense-aware recovery: ${DEFENSE_AWARE}"
echo "Seed: ${SEED}"
echo "Victim: ${VICTIM_DIR}"
echo "Output: ${OUT_DIR}"

test -s "${VICTIM_DIR}/checkpoint.pth.tar"
test -s "${VICTIM_DIR}/params.json"
test -s "${PROJECT_DIR}/mix_dataset_cifar10.pt"

nvidia-smi
"${PYTHON_BIN}" -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

echo "===== Preflight: verify imports and pretrained models ====="
"${PYTHON_BIN}" -c 'import sys; from pathlib import Path; p=Path("sifra/adversary/transfer.py").resolve(); sys.path.insert(0, str(p.parent)); import wb_recover; from sifra.models import zoo; model=zoo.get_net("vgg16_bn", "cifar", "imagenet", num_classes=10); print("core attack preflight: OK"); del model'

DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;out_path:${OUT_DIR}"

if [[ "${ATTACK}" == "ddae" ]]; then
  mkdir -p "${SHADOW_PATH}"
  SHADOW_COUNT=$(find "${SHADOW_PATH}" -mindepth 2 -maxdepth 2 -type f -name checkpoint.pth.tar 2>/dev/null | wc -l)
  echo "Existing D-DAE shadow checkpoints: ${SHADOW_COUNT}/20"

  if [[ "${SHADOW_COUNT}" -lt 20 ]]; then
    echo "===== Prerequisite: train 20 D-DAE shadow models ====="
    "${PYTHON_BIN}" sifra/adversary/train_shadow.py \
      TinyImageNet200 \
      alexnet \
      --out_path_root "${SHADOW_PATH}" \
      --batch_size 64 \
      --device_id 0 \
      --epochs 5 \
      --num_workers 4 \
      --lr 0.01 \
      --lr_step 3 \
      --lr_gamma 0.5 \
      --pretrained imagenet \
      --num_shadows 20 \
      --num_classes 10
  fi

  SHADOW_COUNT=$(find "${SHADOW_PATH}" -mindepth 2 -maxdepth 2 -type f -name checkpoint.pth.tar | wc -l)
  echo "Validated D-DAE shadow checkpoints: ${SHADOW_COUNT}/20"
  [[ "${SHADOW_COUNT}" -ge 20 ]]

  RECOVER_ARGS="table_size:1000000;shadow_path:${SHADOW_PATH};recover_proc:5;recover_nn:1"

  echo "===== Stage 1: K-Net D-DAE transfer set ====="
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

  echo "===== Stage 2: train K-Net D-DAE substitute ====="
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
  test -s "${CHECKPOINT}"

  "${PYTHON_BIN}" -c 'import sys, torch; checkpoint=torch.load(sys.argv[1], map_location="cpu", weights_only=False); transfer=torch.load(sys.argv[2], map_location="cpu", weights_only=False); print("checkpoint epoch:", checkpoint.get("epoch")); print("substitute best_acc:", checkpoint.get("best_acc")); print("transfer samples:", len(transfer)); assert len(transfer)==50000' "${CHECKPOINT}" "${OUT_DIR}/transferset.pickle"
else
  RECOVER_ARGS="table_size:1000000;recover_norm:1;tolerance:0.01;concentration_factor:8.0;recover_proc:5"

  JBDA_ARGS=(
    jbtr3
    "${VICTIM_DIR}"
    honeytunnel
    "${DEFENSE_ARGS}"
    --quantize 0
    --defense_aware "${DEFENSE_AWARE}"
    --hardlabel "${HARDLABEL}"
    --model_adv vgg16_bn
    --pretrained imagenet
    --out_dir "${OUT_DIR}"
    --testdataset CIFAR10
    --device_id 0
    --queryset TinyImageNet200
    --query_batch_size "${QUERY_BATCH_SIZE}"
    --budget "${BUDGET}"
    --epochs "${TRAIN_EPOCHS}"
    --batch_size "${TRAIN_BATCH_SIZE}"
    --num_workers 4
    --lr 0.1
    --momentum 0.5
    --lr_step 10
    --lr_gamma 0.5
    --seedsize 10000
    --epsilon 0.1
    --T 8
  )

  if [[ "${DEFENSE_AWARE}" == "1" ]]; then
    JBDA_ARGS+=(--recover_args "${RECOVER_ARGS}")
  fi

  echo "===== Run JBDA-TR ${ATTACK} attack ====="
  "${PYTHON_BIN}" sifra/adversary/jacobian.py "${JBDA_ARGS[@]}"

  test -s "${OUT_DIR}/params_transfer.json"
  CHECKPOINT=$(find "${OUT_DIR}" -maxdepth 1 -type f -name 'checkpoint.*.pth.tar' -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)
  test -n "${CHECKPOINT}"
  test -s "${CHECKPOINT}"

  "${PYTHON_BIN}" -c 'import sys, torch; checkpoint=torch.load(sys.argv[1], map_location="cpu", weights_only=False); print("checkpoint:", sys.argv[1]); print("checkpoint epoch:", checkpoint.get("epoch")); print("substitute best_acc:", checkpoint.get("best_acc")); print("state_dict entries:", len(checkpoint.get("state_dict", {})))' "${CHECKPOINT}"
fi

echo "===== Generated files ====="
find "${OUT_DIR}" -maxdepth 1 -type f -printf "%f: %s bytes\n" | sort

echo "===== Neural Honeytrace core attack completed: $(date) ====="
