"""Redundant class-conditional SIFRA encoding for cross-architecture transfer."""

from __future__ import annotations

import hashlib
import hmac
import os.path as osp
import pickle

import torch
import torch.nn.functional as F

from sifra.utils.type_checks import TypeCheck

from .blackbox import Blackbox
from .sifra_fingerprint_v2 import (
    FingerprintCodebook,
    PosteriorFingerprintEncoder,
    class_conditional_layout,
)


LOGICAL_BITS_PER_CLASS = 3
PHYSICAL_BITS_PER_CLASS = 4


def redundant_class_conditional_layout(
    probabilities: torch.Tensor,
    payload_bits: int,
    secret: bytes | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return 30 logical slots carried by 40 disjoint physical pairs on CIFAR-10.

    Each Top-1 class has three logical bits. A secret-derived choice duplicates
    one logical bit into a fourth independent carrier pair, so a clone can
    average two observations for that bit without reducing the logical payload.
    """
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape [batch, classes]")
    classes = probabilities.shape[1]
    expected_payload = classes * LOGICAL_BITS_PER_CLASS
    if payload_bits != expected_payload:
        raise ValueError(
            "payload_bits must equal classes * logical bits per class ({} != {})".format(
                expected_payload, payload_bits
            )
        )
    physical_payload = classes * PHYSICAL_BITS_PER_CLASS
    physical_slots, pairs = class_conditional_layout(
        probabilities,
        physical_payload,
        secret,
        bits_per_class=PHYSICAL_BITS_PER_CLASS,
    )
    if isinstance(secret, str):
        secret = secret.encode("utf-8")
    if not secret:
        raise ValueError("secret must not be empty")

    top1 = probabilities.argmax(dim=1)
    repeat_table = torch.tensor(
        [
            int.from_bytes(
                hmac.new(
                    secret,
                    "SIFRA-AR-repeat:{}".format(class_id).encode("ascii"),
                    hashlib.sha256,
                ).digest()[:4],
                "big",
            )
            % LOGICAL_BITS_PER_CLASS
            for class_id in range(classes)
        ],
        device=probabilities.device,
        dtype=torch.long,
    )
    offsets = physical_slots.remainder(PHYSICAL_BITS_PER_CLASS)
    logical_offsets = torch.where(
        offsets == PHYSICAL_BITS_PER_CLASS - 1,
        repeat_table[top1].unsqueeze(1).expand_as(offsets),
        offsets,
    )
    logical_slots = top1.unsqueeze(1) * LOGICAL_BITS_PER_CLASS + logical_offsets
    return logical_slots.long(), pairs.long()


class RedundantUniversalSIFRA(Blackbox):
    """Output-level SIFRA wrapper with one secret-selected repeated carrier."""

    def __init__(
        self,
        *args,
        fingerprint_secret,
        default_user_id="anonymous",
        payload_bits=30,
        mix_strength=0.20,
        base_rate=0.20,
        risk_gain=0.80,
        min_risk=0.0,
        top1_margin=1e-6,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if not default_user_id:
            raise ValueError("default_user_id must not be empty")
        if base_rate < 0.0 or risk_gain < 0.0:
            raise ValueError("base_rate and risk_gain must be non-negative")
        if not 0.0 <= min_risk <= 1.0:
            raise ValueError("min_risk must be in [0, 1]")
        self.default_user_id = default_user_id
        self.codebook = FingerprintCodebook(fingerprint_secret, int(payload_bits))
        self.encoder = PosteriorFingerprintEncoder(
            mix_strength=float(mix_strength), top1_margin=float(top1_margin)
        )
        self.base_rate = float(base_rate)
        self.risk_gain = float(risk_gain)
        self.min_risk = float(min_risk)

    def _gate(self, probabilities):
        uncertainty = 1.0 - probabilities.max(dim=1).values
        gate = (self.base_rate + self.risk_gain * uncertainty).clamp(0.0, 1.0)
        return torch.where(uncertainty >= self.min_risk, gate, torch.zeros_like(gate))

    def _record(self, original, protected):
        self.queries.append(
            (original.detach().cpu().numpy(), protected.detach().cpu().numpy())
        )
        if self.out_path is None or self.call_count % 1000 != 0:
            return
        with open(osp.join(self.out_path, "queries.pickle"), "wb") as stream:
            pickle.dump(self.queries, stream)
        distances = self.calc_query_distances(self.queries)
        if self.log_path is not None:
            with open(self.log_path, "a") as stream:
                stream.write("\t".join(str(value) for value in (self.call_count, *distances)) + "\n")

    def __call__(self, query_input, stat=True, return_origin=False, *, user_id=None):
        TypeCheck.multiple_image_blackbox_input_tensor(query_input)
        user_id = self.default_user_id if user_id is None else user_id
        if not user_id:
            raise ValueError("user_id must not be empty")
        with torch.no_grad():
            logits = self.model(query_input.to(self.device))
            original = F.softmax(logits, dim=1)
            slots, pairs = redundant_class_conditional_layout(
                original, self.codebook.payload_bits, self.codebook.secret
            )
            protected = self.encoder.encode(
                original,
                self.codebook.codeword(user_id, device=original.device),
                slots,
                carrier_pair_indices=pairs,
                risk=self._gate(original),
                preserve_top1=True,
            )
        self.call_count += query_input.shape[0]
        if stat:
            self._record(original, protected)
        if return_origin:
            return protected, original
        return protected

    def reset_user_session(self, user_id):
        del user_id
