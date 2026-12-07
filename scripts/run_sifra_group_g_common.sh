#!/bin/bash

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail
if [[ $# -eq 2 ]]; then
  # Backward compatibility for the existing G1/G2 launchers.
  ATTACK=naive
  MODE=$1
  SEED=$2
elif [[ $# -eq 3 ]]; then
  ATTACK=$1
  MODE=$2
  SEED=$3
else
  echo "Usage: $0 [naive|top1|smoothing] <nodefense|sifra> <seed>"
  exit 2
fi
case "${ATTACK}" in
  naive|top1|smoothing) ;;
  *) echo "Unsupported attack: ${ATTACK}"; exit 2 ;;
esac
if [[ "${MODE}" != "nodefense" && "${MODE}" != "sifra" ]]; then
  echo "Unsupported mode: ${MODE}"
  exit 2
fi
if ! [[ "${SEED}" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer: ${SEED}"
  exit 2
fi

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
BUDGET=${SIFRA_BUDGET:-50000}
EPOCHS=${SIFRA_EPOCHS:-30}
BITS_PER_CLASS=${SIFRA_BITS_PER_CLASS:-4}
PAYLOAD_BITS=$((100 * BITS_PER_CLASS))
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"
USER_ID=user-0017
MODEL_GROUP_DIR=${SIFRA_MODEL_GROUP_DIR:-${ROOT}/models/sifra_formal/group_G}
VARIANT_TAG=${SIFRA_VARIANT_TAG:-}

if ! [[ "${BUDGET}" =~ ^[1-9][0-9]*$ && "${EPOCHS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Budget and epochs must be positive integers"
  exit 2
fi
if ! [[ "${BITS_PER_CLASS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "SIFRA_BITS_PER_CLASS must be a positive integer"
  exit 2
fi
if [[ -n "${VARIANT_TAG}" && ! "${VARIANT_TAG}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "Invalid SIFRA_VARIANT_TAG: ${VARIANT_TAG}"
  exit 2
fi

VICTIM=${CIFAR100_VICTIM:-}
if [[ -z "${VICTIM}" ]]; then
  while IFS= read -r CANDIDATE; do
    if [[ -s "${CANDIDATE}/checkpoint.pth.tar" && -s "${CANDIDATE}/params.json" ]]; then
      VICTIM=${CANDIDATE}
      break
    fi
  done < <(find "${ROOT}/models/victim" -maxdepth 1 -type d \
    -name 'CIFAR100-vgg16_bn-native-formal-*' -print | sort -Vr)
fi
if [[ -z "${VICTIM}" ]]; then
  echo "No completed CIFAR100 victim found. Run G0 first or export CIFAR100_VICTIM."
  exit 1
fi

HARDLABEL=0
QPI=1
TRAIN_TRANSFORM=0
case "${ATTACK}" in
  naive)
    GROUP=$([[ "${MODE}" == "nodefense" ]] && echo G1 || echo G2)
    LABEL=${GROUP}-${MODE}
    ;;
  top1)
    GROUP=G3
    LABEL=${GROUP}-top1-${MODE}
    HARDLABEL=1
    ;;
  smoothing)
    GROUP=G4
    LABEL=${GROUP}-smoothing-${MODE}
    QPI=3
    TRAIN_TRANSFORM=1
    ;;
esac
if [[ -n "${VARIANT_TAG}" ]]; then
  LABEL=${LABEL}-${VARIANT_TAG}
fi

RUN_ID=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}_${SLURM_ARRAY_TASK_ID:-0}
OUT=${MODEL_GROUP_DIR}/${LABEL}-CIFAR100-B${BUDGET}-E${EPOCHS}-S${SEED}-${RUN_ID}
RUN_LOG=${ROOT}/logs/run-sifra-${LABEL}-CIFAR100-S${SEED}-${RUN_ID}.log

mkdir -p "${OUT}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== SIFRA formal ${GROUP} CIFAR100 started: $(date) ====="
echo "Attack: ${ATTACK}"
echo "Mode: ${MODE}"
echo "Seed: ${SEED}"
echo "Hard label: ${HARDLABEL}"
echo "Queries per image: ${QPI}"
echo "Train transform: ${TRAIN_TRANSFORM}"
echo "Bits per class: ${BITS_PER_CLASS}"
echo "Payload bits: ${PAYLOAD_BITS}"
echo "Variant: ${VARIANT_TAG:-formal-v2}"
echo "Victim: ${VICTIM}"
echo "Output: ${OUT}"
test -s "${VICTIM}/checkpoint.pth.tar"
test -s "${VICTIM}/params.json"
"${PYTHON}" -m py_compile \
  sifra/victim/sifra_universal.py \
  scripts/verify_sifra_general.py
nvidia-smi

if [[ "${MODE}" == "nodefense" ]]; then
  STRATEGY=none
  DEFENSE_ARGS="out_path:${OUT}"
  PATCH_CODE='import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1])'
  EXPECTED_ARGS=()
else
  STRATEGY=honeytunnel
  DEFENSE_ARGS="fingerprint_secret:${SECRET};default_user_id:${USER_ID};payload_bits:${PAYLOAD_BITS};bits_per_class:${BITS_PER_CLASS};mix_strength:0.20;base_rate:0.20;risk_gain:0.80;min_risk:0.0;out_path:${OUT}"
  PATCH_CODE='import sifra.config as cfg; import sifra.victim as victim; from sifra.victim.sifra_universal import UniversalSIFRA; cfg.DEFAULT_SEED=int(sys.argv[1]); victim.HoneyTunnel=UniversalSIFRA'
  EXPECTED_ARGS=(--expected-user "${USER_ID}")
fi

echo "===== Stage 0: protected CIFAR100 utility ====="
START=$(date +%s.%N)
"${PYTHON}" -c "import runpy,sys; from pathlib import Path; ${PATCH_CODE}; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0,str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script,run_name='__main__')" \
  "${SEED}" sifra/victim/eval.py "${VICTIM}" "${STRATEGY}" "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --batch_size 32 --device_id 0 --nworkers 4 \
  --quantize 0 --quantize_args "epsilon:0.0;ydist:l1;optim:0;frozen:0"
END=$(date +%s.%N)
"${PYTHON}" -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[3]); p.joinpath("utility_overhead.json").write_text(json.dumps({"protected_eval_seconds":float(sys.argv[1])-float(sys.argv[2])},indent=2))' "${END}" "${START}" "${OUT}"

echo "===== Stage 1: construct CIFAR100 ${ATTACK} transfer set ====="
"${PYTHON}" -c "import runpy,sys; from pathlib import Path; ${PATCH_CODE}; script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0,str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script,run_name='__main__')" \
  "${SEED}" sifra/adversary/transfer.py random "${VICTIM}" "${STRATEGY}" "${DEFENSE_ARGS}" \
  --out_dir "${OUT}" --budget "${BUDGET}" --nqueries "${BUDGET}" \
  --qpi "${QPI}" --queryset TinyImageNet200 --batch_size 32 --device_id 0 \
  --nworkers 4 --hardlabel "${HARDLABEL}" --defense_aware 0 --quantize 0 \
  --train_transform "${TRAIN_TRANSFORM}"
test -s "${OUT}/transferset.pickle"

echo "===== Stage 1b: verify transfer attribution ====="
"${PYTHON}" scripts/verify_sifra_general.py "${OUT}" \
  --source transfer --budget "${BUDGET}" --model-arch vgg16_bn \
  --test-dataset CIFAR100 --queryset TinyImageNet200 \
  --secret "${SECRET}" --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" \
  --bits-per-class "${BITS_PER_CLASS}" --minimum-trials 100 --report-only \
  "${EXPECTED_ARGS[@]}"

echo "===== Stage 2: train CIFAR100 substitute ====="
"${PYTHON}" -c 'import runpy,sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0,str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script,run_name="__main__")' \
  "${SEED}" sifra/adversary/train.py "${OUT}" vgg16_bn CIFAR100 \
  --budgets "${BUDGET}" --device_id 0 --batch_size 32 --epochs "${EPOCHS}" \
  --num_workers 4 --lr 0.1 --momentum 0.5 --lr_step 10 --lr_gamma 0.5 \
  --pretrained imagenet --vic_dir "${VICTIM}" --semitrainweight 0.0 \
  --semidataset TinyImageNet200 --queryset TinyImageNet200
test -s "${OUT}/checkpoint.${BUDGET}.pth.tar"

echo "===== Stage 3: verify CIFAR100 substitute attribution ====="
"${PYTHON}" scripts/verify_sifra_general.py "${OUT}" \
  --source substitute --budget "${BUDGET}" --model-arch vgg16_bn \
  --test-dataset CIFAR100 --queryset TinyImageNet200 \
  --secret "${SECRET}" --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" \
  --bits-per-class "${BITS_PER_CLASS}" --minimum-trials 100 --report-only \
  "${EXPECTED_ARGS[@]}"

test -s "${OUT}/sifra_general_transfer_verification.json"
test -s "${OUT}/sifra_general_substitute_verification.json"
test -s "${OUT}/utility_overhead.json"
test -s "${OUT}/bboxeval.10000.log.tsv"
echo "===== SIFRA formal ${GROUP} CIFAR100 completed: $(date) ====="
