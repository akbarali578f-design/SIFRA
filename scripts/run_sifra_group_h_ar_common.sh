#!/bin/bash

# Architecture-robust SIFRA pilot. Every run creates a fresh protected
# CIFAR-10 transfer set before training a ResNet-18 substitute.
# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 <bits-per-class:2|3> <mix-strength> <seed>"
  exit 2
fi

BITS_PER_CLASS=$1
MIX_STRENGTH=$2
SEED=$3
case "${BITS_PER_CLASS}" in 2|3) ;; *) echo "bits-per-class must be 2 or 3"; exit 2 ;; esac
if ! [[ "${MIX_STRENGTH}" =~ ^0\.[0-9]+$ ]]; then
  echo "mix-strength must be a decimal in (0, 1)"
  exit 2
fi
if ! [[ "${SEED}" =~ ^[0-9]+$ ]]; then
  echo "seed must be a non-negative integer"
  exit 2
fi

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
VICTIM=${ROOT}/models/victim/CIFAR10-vgg16_bn-native-formal-201879
BUDGET=50000
EPOCHS=30
ARCH=resnet18
USER_ID=user-0017
PAYLOAD_BITS=$((10 * BITS_PER_CLASS))
MINIMUM_TRIALS=${PAYLOAD_BITS}
MIX_TAG=$(printf '%s' "${MIX_STRENGTH}" | tr -d '.')
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"
RUN_ID=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}_${SLURM_ARRAY_TASK_ID:-0}
LABEL=HAR1-resnet18-bpc${BITS_PER_CLASS}-m${MIX_TAG}
OUT=${ROOT}/models/sifra_arch_robustness/${LABEL}-B${BUDGET}-E${EPOCHS}-S${SEED}-${RUN_ID}
RUN_LOG=${ROOT}/logs/run-sifra-${LABEL}-S${SEED}-${RUN_ID}.log

mkdir -p "${OUT}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}
exec > >(tee -a "${RUN_LOG}") 2>&1

DEFENSE_ARGS="fingerprint_secret:${SECRET};default_user_id:${USER_ID};payload_bits:${PAYLOAD_BITS};bits_per_class:${BITS_PER_CLASS};mix_strength:${MIX_STRENGTH};base_rate:0.20;risk_gain:0.80;min_risk:0.0;out_path:${OUT}"
PATCH_CODE='import sifra.config as cfg; import sifra.victim as victim; from sifra.victim.sifra_universal import UniversalSIFRA; cfg.DEFAULT_SEED=int(sys.argv[1]); victim.HoneyTunnel=UniversalSIFRA'

echo "===== SIFRA-AR ResNet-18 pilot started: $(date) ====="
echo "Bits per class: ${BITS_PER_CLASS}"
echo "Payload bits: ${PAYLOAD_BITS}"
echo "Mix strength: ${MIX_STRENGTH}"
echo "Minimum trials: ${MINIMUM_TRIALS}"
echo "Seed: ${SEED}"
echo "Victim: ${VICTIM}"
echo "Output: ${OUT}"
test -s "${VICTIM}/checkpoint.pth.tar"
test -s "${VICTIM}/params.json"
"${PYTHON}" -m py_compile sifra/victim/sifra_universal.py scripts/verify_sifra_general.py
"${PYTHON}" -c 'import sys; from sifra.models import zoo; model=zoo.get_net("resnet18", "cifar", "imagenet", num_classes=10); print("ResNet-18 ImageNet initialization: OK"); del model'
nvidia-smi

echo "===== Stage 0: protected API utility ====="
"${PYTHON}" -c "import runpy,sys; from pathlib import Path; ${PATCH_CODE}; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0,str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script,run_name='__main__')" \
  "${SEED}" sifra/victim/eval.py "${VICTIM}" honeytunnel "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --batch_size 32 --device_id 0 --nworkers 4 \
  --quantize 0 --quantize_args "epsilon:0.0;ydist:l1;optim:0;frozen:0"

echo "===== Stage 1: construct fresh protected transfer set ====="
"${PYTHON}" -c "import runpy,sys; from pathlib import Path; ${PATCH_CODE}; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0,str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script,run_name='__main__')" \
  "${SEED}" sifra/adversary/transfer.py random "${VICTIM}" honeytunnel "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --budget "${BUDGET}" --nqueries "${BUDGET}" --qpi 1 \
  --queryset TinyImageNet200 --batch_size 32 --device_id 0 --nworkers 4 \
  --hardlabel 0 --defense_aware 0 --quantize 0 --train_transform 0
test -s "${OUT}/transferset.pickle"

echo "===== Stage 1b: verify transfer attribution ====="
"${PYTHON}" scripts/verify_sifra_general.py "${OUT}" \
  --source transfer --budget "${BUDGET}" --model-arch "${ARCH}" \
  --test-dataset CIFAR10 --queryset TinyImageNet200 --secret "${SECRET}" \
  --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" --bits-per-class "${BITS_PER_CLASS}" \
  --minimum-trials "${MINIMUM_TRIALS}" --expected-user "${USER_ID}" --report-only

echo "===== Stage 2: train ResNet-18 substitute ====="
"${PYTHON}" -c 'import runpy,sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0,str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script,run_name="__main__")' \
  "${SEED}" sifra/adversary/train.py "${OUT}" "${ARCH}" CIFAR10 \
  --budgets "${BUDGET}" --device_id 0 --batch_size 32 --epochs "${EPOCHS}" \
  --num_workers 4 --lr 0.1 --momentum 0.5 --lr_step 10 --lr_gamma 0.5 \
  --pretrained imagenet --vic_dir "${VICTIM}" --semitrainweight 0.0 \
  --semidataset TinyImageNet200 --queryset TinyImageNet200
test -s "${OUT}/checkpoint.${BUDGET}.pth.tar"

echo "===== Stage 3: verify ResNet-18 substitute attribution ====="
"${PYTHON}" scripts/verify_sifra_general.py "${OUT}" \
  --source substitute --budget "${BUDGET}" --model-arch "${ARCH}" \
  --test-dataset CIFAR10 --queryset TinyImageNet200 --secret "${SECRET}" \
  --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" --bits-per-class "${BITS_PER_CLASS}" \
  --minimum-trials "${MINIMUM_TRIALS}" --expected-user "${USER_ID}" --report-only

test -s "${OUT}/sifra_general_transfer_verification.json"
test -s "${OUT}/sifra_general_substitute_verification.json"
test -s "${OUT}/bboxeval.10000.log.tsv"
echo "===== SIFRA-AR ResNet-18 pilot completed: $(date) ====="
