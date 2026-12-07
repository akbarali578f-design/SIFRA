#!/bin/bash

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <dawn|ewe|composite|mea> <seed>"
  exit 2
fi

MODE=$1
SEED=$2
if [[ "${MODE}" != "dawn" && "${MODE}" != "ewe" && "${MODE}" != "composite" && "${MODE}" != "mea" ]]; then
  echo "Unsupported baseline: ${MODE}"
  exit 2
fi
if ! [[ "${SEED}" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer"
  exit 2
fi

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
BASE_VICTIM=${ROOT}/models/victim/CIFAR10-vgg16_bn-native-formal-201879
BUDGET=50000
EXTRACT_EPOCHS=30
VICTIM_EPOCHS=100
VICTIM_LR=0.01
VICTIM_LR_STEP=10
VICTIM_PRETRAINED=imagenet
VICTIM_OE_LAMB=1.0
EXTRA_TRAIN_ARGS=()
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"
PAYLOAD_BITS=40
BITS_PER_CLASS=4

case "${MODE}" in
  dawn)
    GROUP=A4
    VICTIM=${BASE_VICTIM}
    ;;
  ewe)
    GROUP=A5
    RUN_TAG=ewe-fixed-v6
    TRAINER=sifra/victim/train_ewe.py
    VICTIM=${ROOT}/models/victim/sifra_formal_baselines/CIFAR10-vgg16_bn-ewe-fixed-v6-S${SEED}
    VICTIM_EPOCHS=30
    VICTIM_LR=0.0002
    VICTIM_LR_STEP=12
    VICTIM_PRETRAINED=${BASE_VICTIM}/checkpoint.pth.tar
    VICTIM_OE_LAMB=0.0
    EXTRA_TRAIN_ARGS=(
      --watermark_interval 10
      --watermark_ce_lamb 1.0
      --ewe_lamb 0.1
      --watermark_warmup_epochs 1
      --watermark_ramp_epochs 4
      --distillation_lamb 3.0
      --distillation_temperature 2.0
      --freeze_feature_layers 24
      --freeze_batchnorm_stats
      --minimum_victim_wsr 0.8
      --minimum_victim_accuracy 88.0
    )
    ;;
  composite)
    GROUP=A6
    RUN_TAG=composite-fixed-v2
    TRAINER=sifra/victim/train_composite.py
    VICTIM=${ROOT}/models/victim/sifra_formal_baselines/CIFAR10-vgg16_bn-composite-fixed-v2-S${SEED}
    ;;
  mea)
    GROUP=A7
    TRAINER=sifra/victim/train_mea.py
    VICTIM=${ROOT}/models/victim/sifra_formal_baselines/CIFAR10-vgg16_bn-mea-S${SEED}
    ;;
esac

RUN_TAG=${RUN_TAG:-${MODE}}

RUN_ID=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}_${SLURM_ARRAY_TASK_ID:-0}
OUT=${ROOT}/models/sifra_formal/group_A/${GROUP}-${RUN_TAG}-B${BUDGET}-E${EXTRACT_EPOCHS}-S${SEED}-${RUN_ID}
RUN_LOG=${ROOT}/logs/run-sifra-${GROUP}-${MODE}-S${SEED}-${RUN_ID}.log

mkdir -p "${OUT}" "${ROOT}/logs" "$(dirname "${VICTIM}")"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== SIFRA formal ${GROUP} started: $(date) ====="
echo "Baseline: ${MODE}"
echo "Seed: ${SEED}"
echo "Victim: ${VICTIM}"
echo "Output: ${OUT}"
nvidia-smi

test -s "${BASE_VICTIM}/checkpoint.pth.tar"
test -s "${BASE_VICTIM}/params.json"
"${PYTHON}" -m py_compile \
  sifra/adversary/transfer.py \
  sifra/adversary/train.py \
  sifra/victim/eval.py \
  sifra/victim/train_ewe.py \
  sifra/victim/train_composite.py \
  sifra/utils/admis_ewe.py \
  sifra/utils/watermark_triggers.py \
  scripts/verify_sifra_v2_substitute.py \
  scripts/verify_baseline_wsr.py

if [[ "${MODE}" != "dawn" && ! -s "${VICTIM}/checkpoint.pth.tar" ]]; then
  echo "===== Stage V: train ${MODE} watermarked victim ====="
  test -s "${TRAINER}"
  "${PYTHON}" -c 'import random, runpy, sys; from pathlib import Path; import numpy as np, torch; import sifra.config as cfg; seed=int(sys.argv[1]); cfg.DEFAULT_SEED=seed; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
    "${SEED}" "${TRAINER}" CIFAR10 vgg16_bn \
    --out_path "${VICTIM}" --batch_size 64 --device_id 0 --epochs "${VICTIM_EPOCHS}" \
    --num_workers 4 --lr "${VICTIM_LR}" --lr_step "${VICTIM_LR_STEP}" --lr_gamma 0.5 \
    --pretrained "${VICTIM_PRETRAINED}" --oe_lamb "${VICTIM_OE_LAMB}" --dataset_oe SVHN \
    "${EXTRA_TRAIN_ARGS[@]}"
fi

test -s "${VICTIM}/checkpoint.pth.tar"
test -s "${VICTIM}/params.json"

if [[ "${MODE}" == "ewe" || "${MODE}" == "composite" ]]; then
  echo "===== Stage P: verify watermarked victim before extraction ====="
  VICTIM_WSR=${VICTIM}/victim_wsr.json
  "${PYTHON}" scripts/verify_baseline_wsr.py \
    --method "${MODE}" --victim-only --victim-dir "${VICTIM}" \
    --reference-dir "${BASE_VICTIM}" --device-id 0 \
    --batch-size 128 --num-workers 4 --output "${VICTIM_WSR}"
  "${PYTHON}" -c 'import json, sys; path=sys.argv[1]; threshold=float(sys.argv[2]); report=json.load(open(path, encoding="utf-8")); score=float(report["victim_raw_trigger_success_rate"]); print(f"victim raw WSR={score:.4f}, required={threshold:.4f}"); assert score >= threshold, "watermarked victim failed WSR preflight; extraction aborted"' "${VICTIM_WSR}" 0.80
  if [[ "${MODE}" == "ewe" ]]; then
    "${PYTHON}" -c 'import sys, torch; path=sys.argv[1]; threshold=float(sys.argv[2]); checkpoint=torch.load(path, map_location="cpu", weights_only=False); accuracy=float(checkpoint["best_acc"]); print(f"victim clean accuracy={accuracy:.2f}%, required={threshold:.2f}%"); assert accuracy >= threshold, "EWE victim failed clean-accuracy preflight; extraction aborted"' "${VICTIM}/checkpoint.pth.tar" 88.0
  fi
fi

DEFENSE_ARGS="out_path:${OUT}"

echo "===== Stage 0: evaluate protected API utility ====="
EVAL_START=$(date +%s.%N)
"${PYTHON}" -c 'import runpy, sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
  "${SEED}" sifra/victim/eval.py "${VICTIM}" "${MODE}" "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --batch_size 32 --device_id 0 --nworkers 4 \
  --quantize 0 --quantize_args "epsilon:0.0;ydist:l1;optim:0;frozen:0"
EVAL_END=$(date +%s.%N)
"${PYTHON}" -c 'import json, pathlib, sys; elapsed=float(sys.argv[1])-float(sys.argv[2]); out=pathlib.Path(sys.argv[3]); (out/"utility_overhead.json").write_text(json.dumps({"protected_eval_seconds": elapsed}, indent=2), encoding="utf-8"); print("protected evaluation seconds:", elapsed)' "${EVAL_END}" "${EVAL_START}" "${OUT}"

echo "===== Stage 1: construct formal transfer set ====="
"${PYTHON}" -c 'import runpy, sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
  "${SEED}" sifra/adversary/transfer.py \
  random "${VICTIM}" "${MODE}" "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --budget "${BUDGET}" --nqueries "${BUDGET}" \
  --qpi 1 --queryset TinyImageNet200 --batch_size 32 --device_id 0 \
  --nworkers 4 --hardlabel 0 --defense_aware 0 --quantize 0 --train_transform 0

test -s "${OUT}/transferset.pickle"
"${PYTHON}" scripts/verify_sifra_v2_substitute.py "${OUT}" \
  --source transfer --budget "${BUDGET}" --secret "${SECRET}" \
  --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" \
  --bits-per-class "${BITS_PER_CLASS}" --report-only

echo "===== Stage 2: train substitute ====="
"${PYTHON}" -c 'import runpy, sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
  "${SEED}" sifra/adversary/train.py "${OUT}" vgg16_bn CIFAR10 \
  --budgets "${BUDGET}" --device_id 0 --batch_size 32 --epochs "${EXTRACT_EPOCHS}" \
  --num_workers 4 --lr 0.1 --momentum 0.5 --lr_step 10 --lr_gamma 0.5 \
  --pretrained imagenet --vic_dir "${VICTIM}" --semitrainweight 0.0 \
  --semidataset TinyImageNet200 --queryset TinyImageNet200

test -s "${OUT}/checkpoint.${BUDGET}.pth.tar"
"${PYTHON}" scripts/verify_sifra_v2_substitute.py "${OUT}" \
  --budget "${BUDGET}" --secret "${SECRET}" --candidate-count 1000 \
  --payload-bits "${PAYLOAD_BITS}" --bits-per-class "${BITS_PER_CLASS}" --report-only

echo "===== Stage 4: verify native ${MODE} watermark success rate ====="
if [[ "${MODE}" == "dawn" ]]; then
  "${PYTHON}" scripts/verify_baseline_wsr.py \
    --method dawn --model-dir "${OUT}" --budget "${BUDGET}" \
    --seed "${SEED}" \
    --device-id 0 --batch-size 128 --num-workers 4 \
    --output "${OUT}/baseline_wsr.json"
else
  "${PYTHON}" scripts/verify_baseline_wsr.py \
    --method "${MODE}" --model-dir "${OUT}" --victim-dir "${VICTIM}" \
    --reference-dir "${BASE_VICTIM}" --budget "${BUDGET}" \
    --device-id 0 --batch-size 128 --num-workers 4 \
    --output "${OUT}/baseline_wsr.json"
fi

echo "===== Validate formal artifacts ====="
test -s "${OUT}/bboxeval.10000.log.tsv"
test -s "${OUT}/utility_overhead.json"
test -s "${OUT}/sifra_v2_transfer_verification.json"
test -s "${OUT}/sifra_v2_substitute_verification.json"
test -s "${OUT}/baseline_wsr.json"
find "${OUT}" -maxdepth 1 -type f -printf "%f: %s bytes\n" | sort
echo "===== SIFRA formal ${GROUP} completed: $(date) ====="
