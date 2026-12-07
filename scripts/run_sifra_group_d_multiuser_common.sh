#!/bin/bash

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <user-NNNN>"
  exit 2
fi
USER_ID=$1
if ! [[ "${USER_ID}" =~ ^user-[0-9]{4}$ ]]; then
  echo "User id must match user-NNNN"
  exit 2
fi
USER_INDEX=$((10#${USER_ID#user-}))
if [[ "${USER_INDEX}" -ge 1000 ]]; then
  echo "D5 user must be inside the 1000-user candidate pool"
  exit 2
fi

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
VICTIM=${ROOT}/models/victim/CIFAR10-vgg16_bn-native-formal-201879
BUDGET=50000
EPOCHS=30
SEED=42
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"
RUN_ID=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}_${SLURM_ARRAY_TASK_ID:-0}
OUT=${ROOT}/models/sifra_formal/group_D/D5-${USER_ID}-B${BUDGET}-E${EPOCHS}-S${SEED}-${RUN_ID}
RUN_LOG=${ROOT}/logs/run-sifra-D5-${USER_ID}-${RUN_ID}.log

mkdir -p "${OUT}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== SIFRA formal D5 multi-user started: $(date) ====="
echo "User: ${USER_ID}"
echo "Seed: ${SEED}"
echo "Victim: ${VICTIM}"
echo "Output: ${OUT}"

test -s "${VICTIM}/checkpoint.pth.tar"
test -s "${VICTIM}/params.json"
test -s "${ROOT}/mix_dataset_cifar10.pt"
"${PYTHON}" -m py_compile \
  sifra/victim/sifra_fingerprint_v2.py \
  sifra/victim/sifra_wrapper_v2.py \
  scripts/verify_sifra_v2_substitute.py
nvidia-smi

STRATEGY=honeytunnel
DEFENSE_ARGS="pos:10;size:5;target_class:9;hard_label:1;fingerprint_secret:${SECRET};default_user_id:${USER_ID};payload_bits:40;bits_per_class:4;mix_strength:0.20;base_rate:0.20;risk_gain:0.80;min_risk:0.0;out_path:${OUT}"
PATCH_CODE='import sifra.config as cfg; import sifra.victim as victim; import sifra.victim.honeytunnel_cifar10 as honey_module; from sifra.victim.sifra_wrapper_v2 import SIFRA; cfg.DEFAULT_SEED=int(sys.argv[1]); victim.HoneyTunnel=SIFRA; honey_module.HoneyTunnel=SIFRA'

echo "===== Stage 1: construct ${USER_ID} transfer set ====="
"${PYTHON}" -c "import runpy, sys; from pathlib import Path; ${PATCH_CODE}; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name='__main__')" \
  "${SEED}" sifra/adversary/transfer.py \
  random "${VICTIM}" "${STRATEGY}" "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --budget "${BUDGET}" --nqueries "${BUDGET}" \
  --qpi 1 --queryset TinyImageNet200 --batch_size 32 --device_id 0 \
  --nworkers 4 --hardlabel 0 --defense_aware 0 --quantize 0 --train_transform 0
test -s "${OUT}/transferset.pickle"

echo "===== Stage 1b: verify transfer attribution ====="
"${PYTHON}" scripts/verify_sifra_v2_substitute.py \
  "${OUT}" --source transfer --budget "${BUDGET}" \
  --secret "${SECRET}" --candidate-count 1000 --payload-bits 40 \
  --bits-per-class 4 --expected-user "${USER_ID}" --report-only

echo "===== Stage 2: train substitute ====="
"${PYTHON}" -c 'import runpy, sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
  "${SEED}" sifra/adversary/train.py "${OUT}" vgg16_bn CIFAR10 \
  --budgets "${BUDGET}" --device_id 0 --batch_size 32 --epochs "${EPOCHS}" \
  --num_workers 4 --lr 0.1 --momentum 0.5 --lr_step 10 --lr_gamma 0.5 \
  --pretrained imagenet --vic_dir "${VICTIM}" --semitrainweight 0.0 \
  --semidataset TinyImageNet200 --queryset TinyImageNet200
test -s "${OUT}/checkpoint.${BUDGET}.pth.tar"

echo "===== Stage 3: verify substitute attribution ====="
"${PYTHON}" scripts/verify_sifra_v2_substitute.py \
  "${OUT}" --budget "${BUDGET}" --secret "${SECRET}" \
  --candidate-count 1000 --payload-bits 40 --bits-per-class 4 \
  --expected-user "${USER_ID}" --report-only

test -s "${OUT}/sifra_v2_transfer_verification.json"
test -s "${OUT}/sifra_v2_substitute_verification.json"
find "${OUT}" -maxdepth 1 -type f -printf "%f: %s bytes\n" | sort
echo "===== SIFRA formal D5 multi-user completed: $(date) ====="
