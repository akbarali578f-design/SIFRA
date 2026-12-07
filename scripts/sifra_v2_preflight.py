"""End-to-end preflight for SIFRA v2 using the formal CIFAR-10 victim."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from sifra.datasets import CIFAR10, modelfamily_to_transforms
from sifra.victim.honeytunnel_cifar10 import HoneyTunnel
from sifra.victim.sifra_fingerprint_v2 import FingerprintVerifier, class_conditional_layout
from sifra.victim.sifra_wrapper_v2 import SIFRA


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--victim", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1024)
    args = parser.parse_args()

    torch.manual_seed(42)
    secret = "sifra-v2-transfer-pilot-test-only"
    user_id = "user-0017"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SIFRA.from_modeldir(
        str(args.victim),
        device=device,
        out_path=None,
        fingerprint_secret=secret,
        default_user_id=user_id,
        payload_bits=40,
        bits_per_class=4,
        mix_strength=0.60,
        base_rate=0.20,
        risk_gain=0.80,
        min_risk=0.0,
    )
    dataset = CIFAR10(
        train=False,
        transform=modelfamily_to_transforms["cifar"]["test"],
        download=False,
    )

    protected_parts = []
    fingerprinted_parts = []
    slot_parts = []
    pair_parts = []
    for start in range(0, args.samples, 32):
        inputs = torch.stack(
            [dataset[index][0] for index in range(start, min(start + 32, args.samples))]
        ).to(device)
        with torch.no_grad():
            protected, original = HoneyTunnel.__call__(
                model,
                inputs,
                stat=False,
                return_origin=True,
            )
            slots, pairs = class_conditional_layout(
                protected,
                40,
                secret,
                bits_per_class=4,
            )
            fingerprinted = model.fingerprint_encoder.encode(
                protected,
                model.codebook.codeword(user_id, device=device),
                slots,
                carrier_pair_indices=pairs,
                risk=model._fingerprint_gate(original, protected),
            )
        protected_parts.append(protected.cpu())
        fingerprinted_parts.append(fingerprinted.cpu())
        slot_parts.append(slots.cpu())
        pair_parts.append(pairs.cpu())

    protected = torch.cat(protected_parts)
    fingerprinted = torch.cat(fingerprinted_parts)
    slots = torch.cat(slot_parts)
    pairs = torch.cat(pair_parts)
    verifier = FingerprintVerifier(model.codebook)
    candidates = [f"user-{index:04d}" for index in range(1000)]
    encoded_result = verifier.attribute(
        fingerprinted,
        slots,
        candidates,
        carrier_pair_indices=pairs,
    )
    control_result = verifier.attribute(
        protected,
        slots,
        candidates,
        carrier_pair_indices=pairs,
    )
    evidence = encoded_result.evidence[user_id]
    report = {
        "samples": args.samples,
        "occupied_slots": int(slots.unique().numel()),
        "class_counts": torch.bincount(
            protected.argmax(dim=1), minlength=10
        ).tolist(),
        "top1_preservation": float(
            (fingerprinted.argmax(dim=1) == protected.argmax(dim=1)).float().mean().item()
        ),
        "simplex_max_error": float(
            (fingerprinted.sum(dim=1) - 1.0).abs().max().item()
        ),
        "mean_l1": float((fingerprinted - protected).abs().sum(dim=1).mean().item()),
        "encoded": {
            "accepted": encoded_result.accepted,
            "attributed_user": encoded_result.user_id,
            "score_gap": encoded_result.score_gap,
            "expected_user_evidence": asdict(evidence),
        },
        "control": {
            "accepted": control_result.accepted,
            "attributed_user": control_result.user_id,
            "score_gap": control_result.score_gap,
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.out_dir / "result.json"
    result_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not encoded_result.accepted or encoded_result.user_id != user_id:
        raise RuntimeError("SIFRA v2 direct attribution failed")
    if control_result.accepted:
        raise RuntimeError("SIFRA v2 control produced a false attribution")
    if report["top1_preservation"] != 1.0 or report["simplex_max_error"] > 1e-5:
        raise RuntimeError("SIFRA v2 utility invariants failed")
    print("SIFRA v2 preflight: OK")


if __name__ == "__main__":
    main()
