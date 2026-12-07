"""SIFRA v2 class-conditional extension of the CIFAR-10 HoneyTunnel wrapper."""

from __future__ import annotations

import torch

from .honeytunnel_cifar10 import HoneyTunnel
from .sifra_fingerprint_v2 import (
    FingerprintCodebook,
    PosteriorFingerprintEncoder,
    class_conditional_layout,
)


class SIFRA(HoneyTunnel):
    """Embed a learnable user fingerprint in every protected posterior."""

    def __init__(
        self,
        *args,
        fingerprint_secret: bytes | str,
        default_user_id: str = "anonymous",
        payload_bits: int = 40,
        bits_per_class: int = 4,
        mix_strength: float = 0.40,
        base_rate: float = 0.20,
        risk_gain: float = 0.80,
        min_risk: float = 0.0,
        top1_margin: float = 1e-6,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if not default_user_id:
            raise ValueError("default_user_id must not be empty")
        if base_rate < 0.0 or risk_gain < 0.0:
            raise ValueError("base_rate and risk_gain must be non-negative")
        if not 0.0 <= min_risk <= 1.0:
            raise ValueError("min_risk must be in [0, 1]")
        if bits_per_class <= 0:
            raise ValueError("bits_per_class must be positive")

        self.default_user_id = default_user_id
        self.bits_per_class = bits_per_class
        self.codebook = FingerprintCodebook(fingerprint_secret, payload_bits)
        self.fingerprint_encoder = PosteriorFingerprintEncoder(
            mix_strength=mix_strength,
            top1_margin=top1_margin,
        )
        self.base_rate = base_rate
        self.risk_gain = risk_gain
        self.min_risk = min_risk
        self.last_fingerprint_slots = None
        self.last_fingerprint_carrier_pairs = None

    def _fingerprint_gate(
        self,
        original: torch.Tensor,
        protected: torch.Tensor,
    ) -> torch.Tensor:
        honeytunnel_risk = 0.5 * (protected - original).abs().sum(dim=1)
        gate = (self.base_rate + self.risk_gain * honeytunnel_risk).clamp(0.0, 1.0)
        return torch.where(
            honeytunnel_risk >= self.min_risk,
            gate,
            torch.zeros_like(gate),
        )

    def __call__(
        self,
        x: torch.Tensor,
        stat: bool = True,
        return_origin: bool = False,
        *,
        user_id: str | None = None,
    ):
        user_id = self.default_user_id if user_id is None else user_id
        if not user_id:
            raise ValueError("user_id must not be empty")

        protected, original = super().__call__(x, stat=False, return_origin=True)
        slots, pairs = class_conditional_layout(
            protected,
            self.codebook.payload_bits,
            self.codebook.secret,
            bits_per_class=self.bits_per_class,
        )
        self.last_fingerprint_slots = slots.detach().cpu()
        self.last_fingerprint_carrier_pairs = pairs.detach().cpu()
        fingerprinted = self.fingerprint_encoder.encode(
            protected,
            self.codebook.codeword(user_id, device=protected.device),
            slots,
            carrier_pair_indices=pairs,
            risk=self._fingerprint_gate(original, protected),
            preserve_top1=True,
        )

        if stat:
            self.call_count += protected.shape[0]
            self.queries.append(
                (
                    original.detach().cpu().numpy(),
                    fingerprinted.detach().cpu().numpy(),
                )
            )
        if return_origin:
            return fingerprinted, original
        return fingerprinted

    def reset_user_session(self, user_id: str) -> None:
        del user_id
