#!/bin/bash

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 <sifra|control> <mix-strength> [payload-bits]"
  exit 2
fi

MODE=$1
MIX_STRENGTH=$2
PAYLOAD_BITS=${3:-32}
if [[ "${PAYLOAD_BITS}" != "32" && "${PAYLOAD_BITS}" != "64" ]]; then
  echo "Unsupported payload length: ${PAYLOAD_BITS}; expected 32 or 64"
  exit 2
fi
case "${MODE}:${MIX_STRENGTH}" in
  sifra:0.02) LABEL=sifra-low ;;
  sifra:0.15) LABEL=sifra-strong ;;
  control:0.00) LABEL=honeytunnel-control ;;
  *) echo "Unsupported configuration: ${MODE}:${MIX_STRENGTH}"; exit 2 ;;
esac

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
VICTIM=${ROOT}/models/victim/CIFAR10-vgg16_bn-native-formal-201879
OUT=${ROOT}/models/sifra_transfer_pilot/${LABEL}-P${PAYLOAD_BITS}-B5000-E5-${SLURM_JOB_ID}
RUN_LOG=${ROOT}/logs/run-${LABEL}-P${PAYLOAD_BITS}-B5000-E5-${SLURM_JOB_ID}.log

BUDGET=5000
EPOCHS=5
SEED=42
USER_ID=user-0017
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"

mkdir -p "${OUT}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== SIFRA transfer pilot started: $(date) ====="
echo "Mode: ${MODE}"
echo "Mix strength: ${MIX_STRENGTH}"
echo "Payload bits: ${PAYLOAD_BITS}"
echo "Budget: ${BUDGET}"
echo "Epochs: ${EPOCHS}"
echo "Victim: ${VICTIM}"
echo "Output: ${OUT}"
nvidia-smi

test -s "${VICTIM}/checkpoint.pth.tar"
test -s "${VICTIM}/params.json"
test -s "${ROOT}/mix_dataset_cifar10.pt"
"${PYTHON}" -m py_compile \
  sifra/victim/sifra_fingerprint.py \
  sifra/victim/sifra_wrapper.py \
  scripts/verify_sifra_substitute.py

if [[ "${MODE}" == "sifra" ]]; then
  DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;fingerprint_secret:${SECRET};default_user_id:${USER_ID};payload_bits:${PAYLOAD_BITS};mix_strength:${MIX_STRENGTH};base_rate:0.10;risk_gain:0.90;min_risk:0.0;out_path:${OUT}"
  echo "===== Stage 1: construct SIFRA transfer set ====="
  "${PYTHON}" -c 'import runpy, sys; from pathlib import Path; import sifra.config as cfg; import sifra.victim as victim; import sifra.victim.honeytunnel_cifar10 as honey_module; from sifra.victim.sifra_wrapper import SIFRA; cfg.DEFAULT_SEED=int(sys.argv[1]); victim.HoneyTunnel=SIFRA; honey_module.HoneyTunnel=SIFRA; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
    "${SEED}" sifra/adversary/transfer.py \
    random "${VICTIM}" honeytunnel "${DEFENSE_ARGS}" \
    --out_dir "${OUT}" --budget "${BUDGET}" --nqueries "${BUDGET}" \
    --qpi 1 --queryset TinyImageNet200 --batch_size 32 --device_id 0 \
    --nworkers 4 --hardlabel 0 --defense_aware 0 --quantize 0 --train_transform 0
else
  DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;out_path:${OUT}"
  echo "===== Stage 1: construct HoneyTunnel control transfer set ====="
  "${PYTHON}" sifra/adversary/transfer.py \
    random "${VICTIM}" honeytunnel "${DEFENSE_ARGS}" \
    --out_dir "${OUT}" --budget "${BUDGET}" --nqueries "${BUDGET}" \
    --qpi 1 --queryset TinyImageNet200 --batch_size 32 --device_id 0 \
    --nworkers 4 --hardlabel 0 --defense_aware 0 --quantize 0 --train_transform 0
fi

test -s "${OUT}/transferset.pickle"

echo "===== Verify fingerprint in transfer labels ====="
TRANSFER_VERIFY_ARGS=("${OUT}" --source transfer --budget "${BUDGET}" --secret "${SECRET}" --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}")
if [[ "${MODE}" == "sifra" ]]; then
  TRANSFER_VERIFY_ARGS+=(--expected-user "${USER_ID}")
fi
"${PYTHON}" scripts/verify_sifra_substitute.py "${TRANSFER_VERIFY_ARGS[@]}"

echo "===== Stage 2: train substitute for ${EPOCHS} epochs ====="
"${PYTHON}" sifra/adversary/train.py \
  "${OUT}" vgg16_bn CIFAR10 \
  --budgets "${BUDGET}" --device_id 0 --batch_size 32 --epochs "${EPOCHS}" \
  --num_workers 4 --lr 0.1 --momentum 0.5 --lr_step 10 --lr_gamma 0.5 \
  --pretrained imagenet --vic_dir "${VICTIM}" --semitrainweight 0.0 \
  --semidataset TinyImageNet200 --queryset TinyImageNet200

test -s "${OUT}/checkpoint.${BUDGET}.pth.tar"

echo "===== Stage 3: verify fingerprint in substitute ====="
VERIFY_ARGS=("${OUT}" --budget "${BUDGET}" --secret "${SECRET}" --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}")
if [[ "${MODE}" == "sifra" ]]; then
  VERIFY_ARGS+=(--expected-user "${USER_ID}")
fi
"${PYTHON}" scripts/verify_sifra_substitute.py "${VERIFY_ARGS[@]}"

echo "===== Validate artifacts ====="
test -s "${OUT}/fingerprint_transfer_verification.json"
test -s "${OUT}/fingerprint_substitute_verification.json"
test -s "${OUT}/fingerprint_slots.pt"
find "${OUT}" -maxdepth 1 -type f -printf "%f: %s bytes\n" | sort
echo "===== SIFRA transfer pilot completed: $(date) ====="
