#!/bin/bash
#SBATCH --job-name=sifra_I0_r50
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-I0-%j.out
#SBATCH --error=slurm-sifra-I0-%j.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
OUT=${ROOT}/models/victim/CIFAR100-resnet50_torchvision-imagenet-${SLURM_JOB_ID}

mkdir -p "${OUT}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=42

echo "===== SIFRA formal I0 ResNet-50 CIFAR100 victim started: $(date) ====="
echo "Output: ${OUT}"
"${PYTHON}" -m py_compile \
  sifra/models/cifar/resnet50_torchvision.py \
  sifra/models/zoo.py \
  scripts/train_sifra_resnet50_cifar100.py
"${PYTHON}" -m unittest -v tests.test_resnet50_torchvision
nvidia-smi

"${PYTHON}" scripts/train_sifra_resnet50_cifar100.py \
  --out-path "${OUT}" --seed 42 --epochs 100 --batch-size 64 \
  --num-workers 4 --lr 0.01 --weight-decay 0.0001 --device-id 0

test -s "${OUT}/checkpoint.pth.tar"
test -s "${OUT}/checkpoint.last.pth.tar"
test -s "${OUT}/params.json"
"${PYTHON}" - "${OUT}" <<'PY'
import json
import sys
import torch

out = sys.argv[1]
params = json.load(open(out + "/params.json"))
checkpoint = torch.load(out + "/checkpoint.pth.tar", map_location="cpu", weights_only=False)
assert params["model_arch"] == "resnet50_torchvision"
assert params["num_classes"] == 100
assert params["pretrained"] == "imagenet"
assert checkpoint["best_acc"] >= 45.0, checkpoint["best_acc"]
print("I0 victim best_acc:", checkpoint["best_acc"])
PY
echo "===== SIFRA formal I0 ResNet-50 CIFAR100 victim completed: $(date) ====="
