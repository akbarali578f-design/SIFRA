#!/bin/bash

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

if [[ $# -ne 7 ]]; then
  echo "Usage: $0 <label> <seed> <mix-strength> <payload-bits> <bits-per-class> <base-rate> <risk-gain>"
  exit 2
fi

LABEL=$1
SEED=$2
MIX_STRENGTH=$3
PAYLOAD_BITS=$4
BITS_PER_CLASS=$5
BASE_RATE=$6
RISK_GAIN=$7

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
VICTIM=${ROOT}/models/victim/CIFAR10-vgg16_bn-native-formal-201879
BUDGET=50000
EPOCHS=30
USER_ID=user-0017
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"
MINIMUM_TRIALS=$((PAYLOAD_BITS < 30 ? PAYLOAD_BITS : 30))

if [[ -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then
  RUN_ID=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
else
  RUN_ID=${SLURM_JOB_ID:-manual}
fi
OUT=${ROOT}/models/sifra_formal/group_E/${LABEL}-B${BUDGET}-E${EPOCHS}-S${SEED}-${RUN_ID}
RUN_LOG=${ROOT}/logs/run-sifra-${LABEL}-B${BUDGET}-E${EPOCHS}-S${SEED}-${RUN_ID}.log

mkdir -p "${OUT}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== SIFRA formal Group E extraction started: $(date) ====="
echo "Label: ${LABEL}"
echo "Seed: ${SEED}"
echo "Mix strength: ${MIX_STRENGTH}"
echo "Payload bits: ${PAYLOAD_BITS}"
echo "Bits per class: ${BITS_PER_CLASS}"
echo "Base rate: ${BASE_RATE}"
echo "Risk gain: ${RISK_GAIN}"
echo "Output: ${OUT}"

test -s "${VICTIM}/checkpoint.pth.tar"
test -s "${ROOT}/mix_dataset_cifar10.pt"
"${PYTHON}" -m py_compile \
  sifra/victim/sifra_fingerprint_v2.py \
  sifra/victim/sifra_wrapper_v2.py \
  scripts/verify_sifra_v2_substitute.py
nvidia-smi

DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;fingerprint_secret:${SECRET};default_user_id:${USER_ID};payload_bits:${PAYLOAD_BITS};bits_per_class:${BITS_PER_CLASS};mix_strength:${MIX_STRENGTH};base_rate:${BASE_RATE};risk_gain:${RISK_GAIN};min_risk:0.0;out_path:${OUT}"
PATCH_CODE='import sifra.config as cfg; import sifra.victim as victim; import sifra.victim.honeytunnel_cifar10 as honey_module; from sifra.victim.sifra_wrapper_v2 import SIFRA; cfg.DEFAULT_SEED=int(sys.argv[1]); victim.HoneyTunnel=SIFRA; honey_module.HoneyTunnel=SIFRA'

echo "===== Stage 0: evaluate protected API utility ====="
EVAL_START=$(date +%s.%N)
"${PYTHON}" -c "import runpy, sys; from pathlib import Path; ${PATCH_CODE}; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name='__main__')" \
  "${SEED}" sifra/victim/eval.py \
  "${VICTIM}" honeytunnel "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --batch_size 32 --device_id 0 --nworkers 4 \
  --quantize 0 --quantize_args "epsilon:0.0;ydist:l1;optim:0;frozen:0"
EVAL_END=$(date +%s.%N)
"${PYTHON}" -c 'import json, pathlib, sys; elapsed=float(sys.argv[1])-float(sys.argv[2]); out=pathlib.Path(sys.argv[3]); (out/"utility_overhead.json").write_text(json.dumps({"protected_eval_seconds": elapsed}, indent=2), encoding="utf-8")' "${EVAL_END}" "${EVAL_START}" "${OUT}"

echo "===== Stage 1: construct transfer set ====="
"${PYTHON}" -c "import runpy, sys; from pathlib import Path; ${PATCH_CODE}; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name='__main__')" \
  "${SEED}" sifra/adversary/transfer.py \
  random "${VICTIM}" honeytunnel "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --budget "${BUDGET}" --nqueries "${BUDGET}" \
  --qpi 1 --queryset TinyImageNet200 --batch_size 32 --device_id 0 \
  --nworkers 4 --hardlabel 0 --defense_aware 0 --quantize 0 --train_transform 0

test -s "${OUT}/transferset.pickle"
test -s "${OUT}/params_transfer.json"

echo "===== Stage 1b: verify transfer fingerprint ====="
"${PYTHON}" scripts/verify_sifra_v2_substitute.py "${OUT}" \
  --source transfer --budget "${BUDGET}" --secret "${SECRET}" \
  --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" \
  --bits-per-class "${BITS_PER_CLASS}" --minimum-trials "${MINIMUM_TRIALS}" \
  --expected-user "${USER_ID}" --report-only

echo "===== Stage 2: train substitute ====="
"${PYTHON}" -c 'import runpy, sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
  "${SEED}" sifra/adversary/train.py "${OUT}" vgg16_bn CIFAR10 \
  --budgets "${BUDGET}" --device_id 0 --batch_size 32 --epochs "${EPOCHS}" \
  --num_workers 4 --lr 0.1 --momentum 0.5 --lr_step 10 --lr_gamma 0.5 \
  --pretrained imagenet --vic_dir "${VICTIM}" --semitrainweight 0.0 \
  --semidataset TinyImageNet200 --queryset TinyImageNet200

test -s "${OUT}/checkpoint.${BUDGET}.pth.tar"
test -s "${OUT}/params_train.json"

echo "===== Stage 3: verify substitute fingerprint ====="
"${PYTHON}" scripts/verify_sifra_v2_substitute.py "${OUT}" \
  --budget "${BUDGET}" --secret "${SECRET}" \
  --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" \
  --bits-per-class "${BITS_PER_CLASS}" --minimum-trials "${MINIMUM_TRIALS}" \
  --expected-user "${USER_ID}" --report-only

test -s "${OUT}/sifra_v2_metadata.pt"
test -s "${OUT}/sifra_v2_transfer_verification.json"
test -s "${OUT}/sifra_v2_substitute_verification.json"
test -s "${OUT}/bboxeval.10000.log.tsv"
test -s "${OUT}/utility_overhead.json"
find "${OUT}" -maxdepth 1 -type f -printf "%f: %s bytes\n" | sort
echo "===== SIFRA formal Group E extraction completed: $(date) ====="
