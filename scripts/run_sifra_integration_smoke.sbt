#!/bin/bash
#SBATCH --job-name=sifra_integration_smoke
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-integration-smoke-%j.out
#SBATCH --error=slurm-sifra-integration-smoke-%j.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

PROJECT_DIR="${SIFRA_ROOT}"
PYTHON_BIN="${SIFRA_PYTHON:-python}"
VICTIM_DIR=${PROJECT_DIR}/models/victim/CIFAR10-vgg16_bn-native-formal-201879
OUT_DIR=${PROJECT_DIR}/results/sifra_smoke-${SLURM_JOB_ID}

mkdir -p "${PROJECT_DIR}/logs" "${OUT_DIR}"
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
export SIFRA_SMOKE_OUT="${OUT_DIR}"
export SIFRA_VICTIM_DIR="${VICTIM_DIR}"

echo "===== SIFRA integration smoke started: $(date) ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Victim: ${VICTIM_DIR}"
echo "Output: ${OUT_DIR}"
nvidia-smi

test -f "${VICTIM_DIR}/params.json"
test -f "${VICTIM_DIR}/checkpoint.pth.tar"
test -f "${PROJECT_DIR}/mix_dataset_cifar10.pt"

"${PYTHON_BIN}" -m py_compile \
  sifra/victim/sifra_fingerprint.py \
  sifra/victim/sifra_wrapper.py

"${PYTHON_BIN}" - <<'PY'
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch

from sifra.datasets import CIFAR10, modelfamily_to_transforms
from sifra.victim.sifra_fingerprint import FingerprintVerifier, semantic_slots
from sifra.victim.sifra_wrapper import SIFRA


torch.manual_seed(42)
device = torch.device("cuda")
out_dir = Path(os.environ["SIFRA_SMOKE_OUT"])
victim_dir = os.environ["SIFRA_VICTIM_DIR"]

# This key is deliberately test-only. A production key must not be committed.
secret = "sifra-integration-smoke-test-only"
payload_bits = 32
candidate_users = ["user-03", "user-17", "user-29", "user-81"]

dataset = CIFAR10(
    train=False,
    transform=modelfamily_to_transforms["cifar"]["test"],
    download=False,
)
inputs = torch.stack([dataset[index][0] for index in range(512)])

sifra = SIFRA.from_modeldir(
    victim_dir,
    device=device,
    out_path=str(out_dir),
    fingerprint_secret=secret,
    default_user_id="user-17",
    payload_bits=payload_bits,
    mix_strength=0.65,
    base_rate=1.0,
    risk_gain=0.0,
    min_risk=0.0,
)


def query_as(user_id):
    responses = []
    for start in range(0, len(inputs), 32):
        batch = inputs[start : start + 32].to(device)
        with torch.no_grad():
            responses.append(sifra(batch, stat=False, user_id=user_id).cpu())
    return torch.cat(responses)


responses = {
    "user-17": query_as("user-17"),
    "user-29": query_as("user-29"),
}
verifier = FingerprintVerifier(sifra.codebook, alpha=1e-6, minimum_trials=20)

report = {}
failures = []
for actual_user, posterior in responses.items():
    assert torch.isfinite(posterior).all()
    assert (posterior >= 0).all()
    assert torch.allclose(posterior.sum(dim=1), torch.ones(len(posterior)), atol=1e-5)

    slots = semantic_slots(posterior, payload_bits, secret)
    result = verifier.attribute(posterior, slots, candidate_users)
    best_scoring_user = max(
        result.evidence,
        key=lambda user_id: result.evidence[user_id].score,
    )
    report[actual_user] = {
        "attributed_user": result.user_id,
        "best_scoring_user": best_scoring_user,
        "accepted": result.accepted,
        "score_gap": result.score_gap,
        "evidence": {
            user_id: asdict(evidence)
            for user_id, evidence in result.evidence.items()
        },
    }
    if not result.accepted or result.user_id != actual_user:
        failures.append(
            f"actual={actual_user}, attributed={result.user_id}, "
            f"score_gap={result.score_gap:.6f}"
        )

result_path = out_dir / "result.json"
result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
print(f"saved: {result_path}")
if failures:
    raise RuntimeError("attribution failed: " + "; ".join(failures))
print("SIFRA end-to-end integration smoke: OK")
PY

echo "===== SIFRA integration smoke completed: $(date) ====="
