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
  echo "Usage: $0 <nodefense|sifra> <seed>"
  exit 2
fi

MODE=$1
SEED=$2
case "${MODE}" in nodefense|sifra) ;; *) echo "Unsupported mode: ${MODE}"; exit 2 ;; esac
case "${SEED}" in 7|42|123) ;; *) echo "Use one of the formal seeds: 7, 42, 123"; exit 2 ;; esac

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
## Defaults reproduce the initial pilot.  Formal follow-up launchers override
## the epoch schedule through environment variables without changing protocol
## details such as the victim, query budget, payload, or verification rule.
BUDGET=${SIFRA_BUDGET:-50000}
EPOCHS=${SIFRA_EPOCHS:-30}
TRAIN_LR=${SIFRA_TRAIN_LR:-0.01}
LR_STEP=${SIFRA_LR_STEP:-10}
LR_GAMMA=${SIFRA_LR_GAMMA:-0.5}
BITS_PER_CLASS=6
PAYLOAD_BITS=600
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"
USER_ID=user-0017
MODEL_GROUP_DIR=${SIFRA_MODEL_GROUP_DIR:-${ROOT}/models/sifra_formal/group_I}

VICTIM=${RESNET50_CIFAR100_VICTIM:-}
if [[ -z "${VICTIM}" ]]; then
  while IFS= read -r candidate; do
    if [[ -s "${candidate}/checkpoint.pth.tar" && -s "${candidate}/params.json" ]]; then
      VICTIM=${candidate}
      break
    fi
  done < <(find "${ROOT}/models/victim" -maxdepth 1 -type d \
    -name 'CIFAR100-resnet50_torchvision-imagenet-*' -print | sort -Vr)
fi
if [[ -z "${VICTIM}" ]]; then
  echo "No completed ResNet-50 CIFAR100 victim found. Run I0 first or export RESNET50_CIFAR100_VICTIM."
  exit 1
fi

if [[ "${MODE}" == "nodefense" ]]; then
  GROUP=I1
  STRATEGY=none
  DEFENSE_ARGS="out_path:__OUT__"
  PATCH_CODE='import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1])'
  EXPECTED_ARGS=()
else
  GROUP=I2
  STRATEGY=honeytunnel
  DEFENSE_ARGS="fingerprint_secret:${SECRET};default_user_id:${USER_ID};payload_bits:${PAYLOAD_BITS};bits_per_class:${BITS_PER_CLASS};mix_strength:0.20;base_rate:0.20;risk_gain:0.80;min_risk:0.0;out_path:__OUT__"
  PATCH_CODE='import sifra.config as cfg; import sifra.victim as victim; from sifra.victim.sifra_universal import UniversalSIFRA; cfg.DEFAULT_SEED=int(sys.argv[1]); victim.HoneyTunnel=UniversalSIFRA'
  EXPECTED_ARGS=(--expected-user "${USER_ID}")
fi

RUN_ID=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}_${SLURM_ARRAY_TASK_ID:-0}
OUT=${MODEL_GROUP_DIR}/${GROUP}-${MODE}-resnet50_torchvision-CIFAR100-B${BUDGET}-E${EPOCHS}-S${SEED}-${RUN_ID}
RUN_LOG=${ROOT}/logs/run-sifra-${GROUP}-${MODE}-resnet50-CIFAR100-S${SEED}-${RUN_ID}.log
DEFENSE_ARGS=${DEFENSE_ARGS/__OUT__/${OUT}}

mkdir -p "${OUT}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== SIFRA formal ${GROUP} ResNet-50 started: $(date) ====="
echo "Mode: ${MODE}"
echo "Seed: ${SEED}"
echo "Victim: ${VICTIM}"
echo "Output: ${OUT}"
echo "Payload: ${PAYLOAD_BITS} bits (${BITS_PER_CLASS} bits/class)"
echo "Substitute schedule: epochs=${EPOCHS}, lr=${TRAIN_LR}, lr_step=${LR_STEP}, lr_gamma=${LR_GAMMA}"
test -s "${VICTIM}/checkpoint.pth.tar"
test -s "${VICTIM}/params.json"
"${PYTHON}" -m py_compile \
  sifra/models/cifar/resnet50_torchvision.py \
  sifra/models/zoo.py \
  sifra/victim/sifra_universal.py \
  scripts/verify_sifra_general.py
nvidia-smi

echo "===== Stage 0: protected utility ====="
START=$(date +%s.%N)
"${PYTHON}" -c "import runpy,sys; from pathlib import Path; ${PATCH_CODE}; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0,str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script,run_name='__main__')" \
  "${SEED}" sifra/victim/eval.py "${VICTIM}" "${STRATEGY}" "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --batch_size 32 --device_id 0 --nworkers 4 \
  --quantize 0 --quantize_args "epsilon:0.0;ydist:l1;optim:0;frozen:0"
END=$(date +%s.%N)
"${PYTHON}" -c 'import json,pathlib,sys; pathlib.Path(sys.argv[3]).joinpath("utility_overhead.json").write_text(json.dumps({"protected_eval_seconds":float(sys.argv[1])-float(sys.argv[2])},indent=2))' "${END}" "${START}" "${OUT}"

echo "===== Stage 1: construct transfer set ====="
"${PYTHON}" -c "import runpy,sys; from pathlib import Path; ${PATCH_CODE}; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0,str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script,run_name='__main__')" \
  "${SEED}" sifra/adversary/transfer.py random "${VICTIM}" "${STRATEGY}" "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --budget "${BUDGET}" --nqueries "${BUDGET}" --qpi 1 \
  --queryset TinyImageNet200 --batch_size 32 --device_id 0 --nworkers 4 \
  --hardlabel 0 --defense_aware 0 --quantize 0 --train_transform 0
test -s "${OUT}/transferset.pickle"

echo "===== Stage 1b: verify transfer attribution ====="
"${PYTHON}" scripts/verify_sifra_general.py "${OUT}" \
  --source transfer --budget "${BUDGET}" --model-arch resnet50_torchvision \
  --test-dataset CIFAR100 --queryset TinyImageNet200 --secret "${SECRET}" \
  --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" \
  --bits-per-class "${BITS_PER_CLASS}" --minimum-trials 100 --report-only \
  "${EXPECTED_ARGS[@]}"

echo "===== Stage 2: train matched ResNet-50 substitute ====="
"${PYTHON}" -c 'import runpy,sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0,str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script,run_name="__main__")' \
  "${SEED}" sifra/adversary/train.py "${OUT}" resnet50_torchvision CIFAR100 \
  --budgets "${BUDGET}" --device_id 0 --batch_size 32 --epochs "${EPOCHS}" \
  --num_workers 4 --lr "${TRAIN_LR}" --momentum 0.9 --lr_step "${LR_STEP}" --lr_gamma "${LR_GAMMA}" \
  --pretrained imagenet --vic_dir "${VICTIM}" --semitrainweight 0.0 \
  --semidataset TinyImageNet200 --queryset TinyImageNet200
test -s "${OUT}/checkpoint.${BUDGET}.pth.tar"

echo "===== Stage 3: verify substitute attribution ====="
"${PYTHON}" scripts/verify_sifra_general.py "${OUT}" \
  --source substitute --budget "${BUDGET}" --model-arch resnet50_torchvision \
  --test-dataset CIFAR100 --queryset TinyImageNet200 --secret "${SECRET}" \
  --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" \
  --bits-per-class "${BITS_PER_CLASS}" --minimum-trials 100 --report-only \
  "${EXPECTED_ARGS[@]}"

test -s "${OUT}/sifra_general_transfer_verification.json"
test -s "${OUT}/sifra_general_substitute_verification.json"
test -s "${OUT}/utility_overhead.json"
test -s "${OUT}/bboxeval.10000.log.tsv"
echo "===== SIFRA formal ${GROUP} ResNet-50 completed: $(date) ====="
