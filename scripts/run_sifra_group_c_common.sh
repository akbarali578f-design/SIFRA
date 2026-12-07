#!/bin/bash

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 <top1|smoothing|s4l|pbayes|ddae> <nodefense|sifra> <seed>"
  exit 2
fi

ATTACK=$1
MODE=$2
SEED=$3

case "${ATTACK}" in
  top1) GROUP=C1 ;;
  smoothing) GROUP=C2 ;;
  s4l) GROUP=C3 ;;
  pbayes) GROUP=C4 ;;
  ddae) GROUP=C5 ;;
  *) echo "Unsupported Group C attack: ${ATTACK}"; exit 2 ;;
esac
if [[ "${MODE}" != "nodefense" && "${MODE}" != "sifra" ]]; then
  echo "Unsupported Group C mode: ${MODE}"
  exit 2
fi
if ! [[ "${SEED}" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer"
  exit 2
fi

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
VICTIM=${ROOT}/models/victim/CIFAR10-vgg16_bn-native-formal-201879
SHADOW_PATH=${ROOT}/models/victim/CIFAR10-alexnet-shadow
BUDGET=50000
EPOCHS=30
MIX_STRENGTH=0.20
PAYLOAD_BITS=40
BITS_PER_CLASS=4
USER_ID=user-0017
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"

HARDLABEL=0
QPI=1
TRAIN_TRANSFORM=0
SEMI_WEIGHT=0.0
DEFENSE_AWARE=0
RECOVER_ARGS=

case "${ATTACK}" in
  top1)
    HARDLABEL=1
    ;;
  smoothing)
    QPI=3
    TRAIN_TRANSFORM=1
    ;;
  s4l)
    SEMI_WEIGHT=1.0
    ;;
  pbayes)
    DEFENSE_AWARE=1
    RECOVER_ARGS="table_size:1000000;recover_norm:1;tolerance:0.01;concentration_factor:8.0;recover_proc:5"
    ;;
  ddae)
    DEFENSE_AWARE=1
    RECOVER_ARGS="table_size:1000000;shadow_path:${SHADOW_PATH};recover_proc:5;recover_nn:1"
    ;;
esac

RUN_ID=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}_${SLURM_ARRAY_TASK_ID:-0}
LABEL=${GROUP}-${ATTACK}-${MODE}
OUT=${ROOT}/models/sifra_formal/group_C/${LABEL}-B${BUDGET}-E${EPOCHS}-S${SEED}-${RUN_ID}
RUN_LOG=${ROOT}/logs/run-sifra-${LABEL}-B${BUDGET}-E${EPOCHS}-S${SEED}-${RUN_ID}.log

mkdir -p "${OUT}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== SIFRA formal Group C started: $(date) ====="
echo "Group: ${GROUP}"
echo "Attack: ${ATTACK}"
echo "Mode: ${MODE}"
echo "Budget: ${BUDGET}"
echo "Epochs: ${EPOCHS}"
echo "Seed: ${SEED}"
echo "Hard label: ${HARDLABEL}"
echo "Queries per image: ${QPI}"
echo "Train transform: ${TRAIN_TRANSFORM}"
echo "S4L weight: ${SEMI_WEIGHT}"
echo "Defense-aware recovery: ${DEFENSE_AWARE}"
echo "Victim: ${VICTIM}"
echo "Output: ${OUT}"

test -s "${VICTIM}/checkpoint.pth.tar"
test -s "${VICTIM}/params.json"
if [[ "${MODE}" == "sifra" ]]; then
  test -s "${ROOT}/mix_dataset_cifar10.pt"
fi
if [[ "${ATTACK}" == "ddae" ]]; then
  SHADOW_COUNT=$(find "${SHADOW_PATH}" -mindepth 2 -maxdepth 2 -type f -name checkpoint.pth.tar 2>/dev/null | wc -l)
  echo "D-DAE shadow checkpoints: ${SHADOW_COUNT}/20"
  if [[ "${SHADOW_COUNT}" -lt 20 ]]; then
    echo "[ERROR] C5 requires 20 existing AlexNet shadow checkpoints in ${SHADOW_PATH}"
    exit 1
  fi
fi

"${PYTHON}" -m py_compile \
  sifra/victim/sifra_fingerprint_v2.py \
  sifra/victim/sifra_wrapper_v2.py \
  scripts/verify_sifra_v2_substitute.py
nvidia-smi
"${PYTHON}" -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

if [[ "${DEFENSE_AWARE}" == "1" ]]; then
  "${PYTHON}" -c 'import sys; from pathlib import Path; p=Path("sifra/adversary/transfer.py").resolve(); sys.path.insert(0, str(p.parent)); import wb_recover; print("label-recovery import: OK")'
fi

if [[ "${MODE}" == "nodefense" ]]; then
  STRATEGY=none
  DEFENSE_ARGS="out_path:${OUT}"
  PATCH_CODE='import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1])'
else
  STRATEGY=honeytunnel
  DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;fingerprint_secret:${SECRET};default_user_id:${USER_ID};payload_bits:${PAYLOAD_BITS};bits_per_class:${BITS_PER_CLASS};mix_strength:${MIX_STRENGTH};base_rate:0.20;risk_gain:0.80;min_risk:0.0;out_path:${OUT}"
  PATCH_CODE='import sifra.config as cfg; import sifra.victim as victim; import sifra.victim.honeytunnel_cifar10 as honey_module; from sifra.victim.sifra_wrapper_v2 import SIFRA; cfg.DEFAULT_SEED=int(sys.argv[1]); victim.HoneyTunnel=SIFRA; honey_module.HoneyTunnel=SIFRA'
fi

echo "===== Stage 0: evaluate protected API utility ====="
EVAL_START=$(date +%s.%N)
"${PYTHON}" -c "import runpy, sys; from pathlib import Path; ${PATCH_CODE}; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name='__main__')" \
  "${SEED}" sifra/victim/eval.py \
  "${VICTIM}" "${STRATEGY}" "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --batch_size 32 --device_id 0 --nworkers 4 \
  --quantize 0 --quantize_args "epsilon:0.0;ydist:l1;optim:0;frozen:0"
EVAL_END=$(date +%s.%N)
"${PYTHON}" -c 'import json, pathlib, sys; elapsed=float(sys.argv[1])-float(sys.argv[2]); out=pathlib.Path(sys.argv[3]); (out/"utility_overhead.json").write_text(json.dumps({"protected_eval_seconds": elapsed}, indent=2), encoding="utf-8"); print("protected evaluation seconds:", elapsed)' "${EVAL_END}" "${EVAL_START}" "${OUT}"

echo "===== Stage 1: construct ${ATTACK} transfer set ====="
TRANSFER_ARGS=(
  random "${VICTIM}" "${STRATEGY}" "${DEFENSE_ARGS}"
  --out_dir "${OUT}" --budget "${BUDGET}" --nqueries "${BUDGET}"
  --qpi "${QPI}" --queryset TinyImageNet200 --batch_size 32 --device_id 0
  --nworkers 4 --hardlabel "${HARDLABEL}" --defense_aware "${DEFENSE_AWARE}"
  --quantize 0 --train_transform "${TRAIN_TRANSFORM}"
)
if [[ "${DEFENSE_AWARE}" == "1" ]]; then
  TRANSFER_ARGS+=(--recover_args "${RECOVER_ARGS}")
fi
"${PYTHON}" -c "import runpy, sys; from pathlib import Path; ${PATCH_CODE}; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name='__main__')" \
  "${SEED}" sifra/adversary/transfer.py "${TRANSFER_ARGS[@]}"

test -s "${OUT}/transferset.pickle"
test -s "${OUT}/params_transfer.json"

echo "===== Stage 1b: measure fingerprint in attack labels ====="
TRANSFER_VERIFY=("${OUT}" --source transfer --budget "${BUDGET}" --secret "${SECRET}" --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" --bits-per-class "${BITS_PER_CLASS}" --report-only)
if [[ "${MODE}" == "sifra" ]]; then
  TRANSFER_VERIFY+=(--expected-user "${USER_ID}")
fi
"${PYTHON}" scripts/verify_sifra_v2_substitute.py "${TRANSFER_VERIFY[@]}"

echo "===== Stage 2: train substitute for ${EPOCHS} epochs ====="
"${PYTHON}" -c 'import runpy, sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
  "${SEED}" sifra/adversary/train.py "${OUT}" vgg16_bn CIFAR10 \
  --budgets "${BUDGET}" --device_id 0 --batch_size 32 --epochs "${EPOCHS}" \
  --num_workers 4 --lr 0.1 --momentum 0.5 --lr_step 10 --lr_gamma 0.5 \
  --pretrained imagenet --vic_dir "${VICTIM}" --semitrainweight "${SEMI_WEIGHT}" \
  --semidataset TinyImageNet200 --queryset TinyImageNet200

test -s "${OUT}/checkpoint.${BUDGET}.pth.tar"
test -s "${OUT}/params_train.json"

echo "===== Stage 3: measure fingerprint in substitute ====="
VERIFY_ARGS=("${OUT}" --budget "${BUDGET}" --secret "${SECRET}" --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" --bits-per-class "${BITS_PER_CLASS}" --report-only)
if [[ "${MODE}" == "sifra" ]]; then
  VERIFY_ARGS+=(--expected-user "${USER_ID}")
fi
"${PYTHON}" scripts/verify_sifra_v2_substitute.py "${VERIFY_ARGS[@]}"

echo "===== Validate Group C artifacts ====="
test -s "${OUT}/sifra_v2_transfer_verification.json"
test -s "${OUT}/sifra_v2_substitute_verification.json"
test -s "${OUT}/bboxeval.10000.log.tsv"
test -s "${OUT}/utility_overhead.json"
find "${OUT}" -maxdepth 1 -type f -printf "%f: %s bytes\n" | sort
echo "===== SIFRA formal ${GROUP} completed: $(date) ====="
