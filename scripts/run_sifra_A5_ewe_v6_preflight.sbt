#!/bin/bash
#SBATCH --job-name=sifra_A5_v6_pre
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-A5-v6-preflight-%j.out
#SBATCH --error=slurm-sifra-A5-v6-preflight-%j.err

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
BASE_VICTIM=${ROOT}/models/victim/CIFAR10-vgg16_bn-native-formal-201879
BASE_CHECKPOINT=${BASE_VICTIM}/checkpoint.pth.tar
SEED=42
EPOCHS=30
MIN_ACCURACY=88.0
MIN_WSR=0.80
VICTIM=${ROOT}/models/victim/sifra_preflight/CIFAR10-vgg16_bn-ewe-fixed-v6-S${SEED}-${SLURM_JOB_ID}

mkdir -p "${ROOT}/logs" "${VICTIM}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PYTHONHASHSEED=${SEED}

echo "===== A5 EWE v6 preflight started: $(date) ====="
echo "Seed: ${SEED}"
echo "Epochs: ${EPOCHS}"
echo "Base checkpoint: ${BASE_CHECKPOINT}"
echo "Victim: ${VICTIM}"
nvidia-smi

test -s "${BASE_CHECKPOINT}"
"${PYTHON}" -m py_compile \
  sifra/victim/train_ewe.py \
  sifra/utils/admis_ewe.py \
  sifra/utils/watermark_triggers.py \
  scripts/verify_baseline_wsr.py \
  tests/test_ewe_v3.py
"${PYTHON}" -m unittest -v tests.test_ewe_v3

echo "===== Distill and fine-tune EWE victim ====="
"${PYTHON}" -c 'import random, runpy, sys; from pathlib import Path; import numpy as np, torch; import sifra.config as cfg; seed=int(sys.argv[1]); cfg.DEFAULT_SEED=seed; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); script=str(Path(sys.argv[2]).resolve()); sys.path.insert(0, str(Path(script).parent)); sys.argv=[script]+sys.argv[3:]; runpy.run_path(script, run_name="__main__")' \
  "${SEED}" sifra/victim/train_ewe.py CIFAR10 vgg16_bn \
  --out_path "${VICTIM}" --batch_size 64 --device_id 0 \
  --epochs "${EPOCHS}" --num_workers 4 --lr 0.0002 \
  --lr_step 12 --lr_gamma 0.5 --pretrained "${BASE_CHECKPOINT}" \
  --oe_lamb 0.0 --watermark_interval 10 \
  --watermark_ce_lamb 1.0 --ewe_lamb 0.1 \
  --watermark_warmup_epochs 1 --watermark_ramp_epochs 4 \
  --distillation_lamb 3.0 --distillation_temperature 2.0 \
  --freeze_feature_layers 24 --freeze_batchnorm_stats \
  --minimum_victim_wsr "${MIN_WSR}" \
  --minimum_victim_accuracy "${MIN_ACCURACY}"

for NAME in \
  checkpoint.pth.tar \
  checkpoint.best_clean.pth.tar \
  checkpoint.best_pareto.pth.tar \
  checkpoint.last.pth.tar; do
  test -s "${VICTIM}/${NAME}"
  echo "===== Verify ${NAME} ====="
  "${PYTHON}" scripts/verify_baseline_wsr.py \
    --method ewe --victim-only --victim-dir "${VICTIM}/${NAME}" \
    --reference-dir "${BASE_VICTIM}" --device-id 0 \
    --batch-size 128 --num-workers 4 \
    --output "${VICTIM}/victim_wsr.${NAME}.json"
done

"${PYTHON}" - "${VICTIM}" "${MIN_ACCURACY}" "${MIN_WSR}" <<'PY'
import json
import pathlib
import sys

import torch

root = pathlib.Path(sys.argv[1])
minimum_accuracy = float(sys.argv[2])
minimum_wsr = float(sys.argv[3])
names = (
    "checkpoint.pth.tar",
    "checkpoint.best_clean.pth.tar",
    "checkpoint.best_pareto.pth.tar",
    "checkpoint.last.pth.tar",
)
summary = {}
for name in names:
    checkpoint = torch.load(root / name, map_location="cpu", weights_only=False)
    report = json.loads((root / f"victim_wsr.{name}.json").read_text())
    summary[name] = {
        "epoch": int(checkpoint["epoch"]),
        "accuracy": float(checkpoint["best_acc"]),
        "recorded_wsr": float(checkpoint.get("watermark_wsr", 0.0)),
        "verified_wsr": float(report["victim_raw_trigger_success_rate"]),
        "pareto_score": checkpoint.get("pareto_score"),
    }

selected = summary["checkpoint.pth.tar"]
summary["selection_passed"] = (
    selected["accuracy"] >= minimum_accuracy
    and selected["verified_wsr"] >= minimum_wsr
)
print(json.dumps(summary, indent=2))
(root / "preflight_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
if not summary["selection_passed"]:
    raise SystemExit(
        "A5 v6 preflight failed: selected checkpoint must satisfy "
        f"accuracy >= {minimum_accuracy:.2f}% and WSR >= {minimum_wsr:.2%}"
    )
PY

echo "===== A5 EWE v6 preflight completed: $(date) ====="
