#!/bin/bash
#SBATCH --job-name=sifra_G0_c100
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-G0-%j.out
#SBATCH --error=slurm-sifra-G0-%j.err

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
OUT=${ROOT}/models/victim/CIFAR100-vgg16_bn-native-formal-${SLURM_JOB_ID}

mkdir -p "${OUT}" "${ROOT}/logs"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=42

echo "===== SIFRA formal G0 CIFAR100 victim started: $(date) ====="
echo "Output: ${OUT}"
nvidia-smi
"${PYTHON}" - <<'PY'
from sifra import datasets
transform = datasets.modelfamily_to_transforms["cifar"]["test"]
train = datasets.CIFAR100(train=True, transform=transform)
test = datasets.CIFAR100(train=False, transform=transform)
assert len(train) == 50000 and len(test) == 10000
assert len(train.classes) == 100
print("CIFAR100 preflight: OK", len(train), len(test), len(train.classes))
PY

"${PYTHON}" sifra/victim/train.py \
  CIFAR100 vgg16_bn --out_path "${OUT}" --device_id 0 \
  --batch_size 64 --epochs 100 --num_workers 4 \
  --lr 0.01 --momentum 0.5 --lr_step 30 --lr_gamma 0.5

test -s "${OUT}/checkpoint.pth.tar"
test -s "${OUT}/params.json"
"${PYTHON}" - "${OUT}/checkpoint.pth.tar" <<'PY'
import sys, torch
checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print("epoch:", checkpoint.get("epoch"))
print("best_acc:", checkpoint.get("best_acc"))
assert checkpoint.get("state_dict")
PY
echo "===== SIFRA formal G0 CIFAR100 victim completed: $(date) ====="
