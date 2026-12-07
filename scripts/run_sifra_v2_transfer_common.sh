#!/bin/bash

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "Usage: $0 <sifra|control> <mix-strength> <budget> <epochs> [seed]"
  exit 2
fi

MODE=$1
MIX_STRENGTH=$2
BUDGET=$3
EPOCHS=$4
SEED=${5:-42}
if [[ "${MODE}" != "sifra" && "${MODE}" != "control" ]]; then
  echo "Unsupported mode: ${MODE}"
  exit 2
fi
if ! [[ "${BUDGET}" =~ ^[0-9]+$ && "${EPOCHS}" =~ ^[0-9]+$ && "${SEED}" =~ ^[0-9]+$ ]]; then
  echo "Budget, epochs, and seed must be non-negative integers"
  exit 2
fi

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
VICTIM=${ROOT}/models/victim/CIFAR10-vgg16_bn-native-formal-201879
PAYLOAD_BITS=40
BITS_PER_CLASS=4
USER_ID=user-0017
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"

if [[ "${MODE}" == "sifra" ]]; then
  LABEL=sifra-v2-s${MIX_STRENGTH}
else
  LABEL=sifra-v2-control
fi
OUT=${ROOT}/models/sifra_v2_transfer/${LABEL}-B${BUDGET}-E${EPOCHS}-S${SEED}-${SLURM_JOB_ID}
RUN_LOG=${ROOT}/logs/run-${LABEL}-B${BUDGET}-E${EPOCHS}-S${SEED}-${SLURM_JOB_ID}.log

mkdir -p "${OUT}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== SIFRA v2 transfer experiment started: $(date) ====="
echo "Mode: ${MODE}"
echo "Mix strength: ${MIX_STRENGTH}"
echo "Payload: ${PAYLOAD_BITS} bits (${BITS_PER_CLASS} per class)"
echo "Budget: ${BUDGET}"
echo "Epochs: ${EPOCHS}"
echo "Seed: ${SEED}"
echo "Victim: ${VICTIM}"
echo "Output: ${OUT}"
nvidia-smi

test -s "${VICTIM}/checkpoint.pth.tar"
test -s "${VICTIM}/params.json"
test -s "${ROOT}/mix_dataset_cifar10.pt"
"${PYTHON}" -m py_compile \
  sifra/victim/sifra_fingerprint_v2.py \
  sifra/victim/sifra_wrapper_v2.py \
  scripts/verify_sifra_v2_substitute.py

if [[ "${MODE}" == "sifra" ]]; then
  DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;fingerprint_secret:${SECRET};default_user_id:${USER_ID};payload_bits:${PAYLOAD_BITS};bits_per_class:${BITS_PER_CLASS};mix_strength:${MIX_STRENGTH};base_rate:0.20;risk_gain:0.80;min_risk:0.0;out_path:${OUT}"
  echo "===== Stage 1: construct SIFRA v2 transfer set ====="
  "${PYTHON}" -c 'import runpy, sys; from pathlib import Path; import sifra.config as cfg; import sifra.victim as victim; import sifra.victim.honeytunnel_cifar10 as honey_module; from sifra.victim.sifra_wrapper_v2 import SIFRA; cfg.DEFAULT_SEED=int(sys.argv[1]); victim.HoneyTunnel=SIFRA; honey_module.HoneyTunnel=SIFRA; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
    "${SEED}" sifra/adversary/transfer.py \
    random "${VICTIM}" honeytunnel "${DEFENSE_ARGS}" \
    --out_dir "${OUT}" --budget "${BUDGET}" --nqueries "${BUDGET}" \
    --qpi 1 --queryset TinyImageNet200 --batch_size 32 --device_id 0 \
    --nworkers 4 --hardlabel 0 --defense_aware 0 --quantize 0 --train_transform 0
else
  DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;out_path:${OUT}"
  echo "===== Stage 1: construct HoneyTunnel control transfer set ====="
  "${PYTHON}" -c 'import runpy, sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
    "${SEED}" sifra/adversary/transfer.py \
    random "${VICTIM}" honeytunnel "${DEFENSE_ARGS}" \
    --out_dir "${OUT}" --budget "${BUDGET}" --nqueries "${BUDGET}" \
    --qpi 1 --queryset TinyImageNet200 --batch_size 32 --device_id 0 \
    --nworkers 4 --hardlabel 0 --defense_aware 0 --quantize 0 --train_transform 0
fi

test -s "${OUT}/transferset.pickle"
echo "===== Verify transfer-label fingerprint ====="
TRANSFER_ARGS=("${OUT}" --source transfer --budget "${BUDGET}" --secret "${SECRET}" --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" --bits-per-class "${BITS_PER_CLASS}")
if [[ "${MODE}" == "sifra" ]]; then
  TRANSFER_ARGS+=(--expected-user "${USER_ID}")
fi
"${PYTHON}" scripts/verify_sifra_v2_substitute.py "${TRANSFER_ARGS[@]}"

echo "===== Stage 2: train substitute ====="
"${PYTHON}" -c 'import runpy, sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
  "${SEED}" sifra/adversary/train.py "${OUT}" vgg16_bn CIFAR10 \
  --budgets "${BUDGET}" --device_id 0 --batch_size 32 --epochs "${EPOCHS}" \
  --num_workers 4 --lr 0.1 --momentum 0.5 --lr_step 10 --lr_gamma 0.5 \
  --pretrained imagenet --vic_dir "${VICTIM}" --semitrainweight 0.0 \
  --semidataset TinyImageNet200 --queryset TinyImageNet200

test -s "${OUT}/checkpoint.${BUDGET}.pth.tar"
echo "===== Stage 3: verify fingerprint in substitute ====="
VERIFY_ARGS=("${OUT}" --budget "${BUDGET}" --secret "${SECRET}" --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" --bits-per-class "${BITS_PER_CLASS}")
if [[ "${MODE}" == "sifra" ]]; then
  VERIFY_ARGS+=(--expected-user "${USER_ID}")
fi
"${PYTHON}" scripts/verify_sifra_v2_substitute.py "${VERIFY_ARGS[@]}"

echo "===== Validate artifacts ====="
test -s "${OUT}/sifra_v2_metadata.pt"
test -s "${OUT}/sifra_v2_transfer_verification.json"
test -s "${OUT}/sifra_v2_substitute_verification.json"
find "${OUT}" -maxdepth 1 -type f -printf "%f: %s bytes\n" | sort
echo "===== SIFRA v2 transfer experiment completed: $(date) ====="
