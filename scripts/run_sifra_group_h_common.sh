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
  echo "Usage: $0 <resnet18|alexnet> <nodefense|sifra> <seed>"
  exit 2
fi
ARCH=$1
MODE=$2
SEED=$3
case "${ARCH}" in resnet18) GROUP=H1 ;; alexnet) GROUP=H2 ;; *) echo "Unsupported architecture: ${ARCH}"; exit 2 ;; esac
if [[ "${MODE}" != "nodefense" && "${MODE}" != "sifra" ]]; then echo "Unsupported mode: ${MODE}"; exit 2; fi
case "${SEED}" in 7) INDEX=0 ;; 42) INDEX=1 ;; 123) INDEX=2 ;; *) echo "Unsupported seed: ${SEED}"; exit 2 ;; esac

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
BUDGET=50000
EPOCHS=30
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"
if [[ "${MODE}" == "nodefense" ]]; then
  SOURCE=${ROOT}/models/sifra_formal/group_A/A1-nodefense-B50000-E30-S${SEED}-207947_${INDEX}
  EXPECTED_ARGS=()
else
  SOURCE=${ROOT}/models/sifra_formal/group_A/A3-sifra-s0.20-B50000-E30-S${SEED}-208063_${INDEX}
  EXPECTED_ARGS=(--expected-user user-0017)
fi
RUN_ID=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}_${SLURM_ARRAY_TASK_ID:-0}
OUT=${ROOT}/models/sifra_formal/group_H/${GROUP}-${ARCH}-${MODE}-B${BUDGET}-E${EPOCHS}-S${SEED}-${RUN_ID}
RUN_LOG=${ROOT}/logs/run-sifra-${GROUP}-${ARCH}-${MODE}-S${SEED}-${RUN_ID}.log

mkdir -p "${OUT}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "===== SIFRA formal ${GROUP} cross-architecture started: $(date) ====="
echo "Architecture: ${ARCH}"
echo "Mode: ${MODE}"
echo "Seed: ${SEED}"
echo "Source: ${SOURCE}"
echo "Output: ${OUT}"
test -s "${SOURCE}/transferset.pickle"
test -s "${SOURCE}/params_transfer.json"
cp "${SOURCE}/transferset.pickle" "${OUT}/transferset.pickle"
cp "${SOURCE}/params_transfer.json" "${OUT}/params_transfer.json"

"${PYTHON}" -m py_compile scripts/verify_sifra_general.py
nvidia-smi
"${PYTHON}" -c 'import sys; from sifra.models import zoo; arch=sys.argv[1]; model=zoo.get_net(arch,"cifar","imagenet",num_classes=10); print(arch,"ImageNet initialization: OK"); del model' "${ARCH}"

echo "===== Stage 1: reconstruct and verify reused transfer labels ====="
"${PYTHON}" scripts/verify_sifra_general.py "${OUT}" \
  --source transfer --budget "${BUDGET}" --model-arch "${ARCH}" \
  --test-dataset CIFAR10 --queryset TinyImageNet200 --secret "${SECRET}" \
  --candidate-count 1000 --payload-bits 40 --bits-per-class 4 \
  --minimum-trials 30 --report-only "${EXPECTED_ARGS[@]}"

echo "===== Stage 2: train ${ARCH} substitute ====="
"${PYTHON}" -c 'import runpy,sys; from pathlib import Path; import sifra.config as cfg; cfg.DEFAULT_SEED=int(sys.argv[1]); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0,str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script,run_name="__main__")' \
  "${SEED}" sifra/adversary/train.py "${OUT}" "${ARCH}" CIFAR10 \
  --budgets "${BUDGET}" --device_id 0 --batch_size 32 --epochs "${EPOCHS}" \
  --num_workers 4 --lr 0.1 --momentum 0.5 --lr_step 10 --lr_gamma 0.5 \
  --pretrained imagenet --vic_dir "${ROOT}/models/victim/CIFAR10-vgg16_bn-native-formal-201879" \
  --semitrainweight 0.0 --semidataset TinyImageNet200 --queryset TinyImageNet200
test -s "${OUT}/checkpoint.${BUDGET}.pth.tar"
test -s "${OUT}/params_train.json"

echo "===== Stage 3: verify ${ARCH} substitute attribution ====="
"${PYTHON}" scripts/verify_sifra_general.py "${OUT}" \
  --source substitute --budget "${BUDGET}" --model-arch "${ARCH}" \
  --test-dataset CIFAR10 --queryset TinyImageNet200 --secret "${SECRET}" \
  --candidate-count 1000 --payload-bits 40 --bits-per-class 4 \
  --minimum-trials 30 --report-only "${EXPECTED_ARGS[@]}"

test -s "${OUT}/sifra_general_transfer_verification.json"
test -s "${OUT}/sifra_general_substitute_verification.json"
test -s "${OUT}/bboxeval.10000.log.tsv"
echo "===== SIFRA formal ${GROUP} cross-architecture completed: $(date) ====="
