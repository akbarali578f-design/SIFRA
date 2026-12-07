"""SIFRA user-attributable extension of the CIFAR-10 HoneyTunnel wrapper."""

from __future__ import annotations

import torch

from .honeytunnel_cifar10 import HoneyTunnel
from .sifra_fingerprint import (
    FingerprintCodebook,
    PosteriorFingerprintEncoder,
    carrier_pairs,
    semantic_slots,
)


class SIFRA(HoneyTunnel):
    """Add risk-adaptive, user-specific fingerprints to HoneyTunnel outputs.

    HoneyTunnel remains responsible for extraction-query handling. SIFRA uses
    the discrepancy between the original and protected posteriors as an online
    risk signal, then embeds a user code in secondary classes without changing
    the protected response's Top-1 class.
    """

    def __init__(
        self,
        *args,
        fingerprint_secret: bytes | str,
        default_user_id: str = "anonymous",
        payload_bits: int = 32,
        mix_strength: float = 0.15,
        base_rate: float = 0.01,
        risk_gain: float = 0.20,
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

        self.default_user_id = default_user_id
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
        # Total variation is bounded by [0, 1] for probability vectors.
        honeytunnel_risk = 0.5 * (protected - original).abs().sum(dim=1)
        gate = self.base_rate + self.risk_gain * honeytunnel_risk
        gate = gate.clamp(0.0, 1.0)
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

        protected, original = super().__call__(
            x,
            stat=False,
            return_origin=True,
        )
        batch_size = protected.shape[0]
        slots = semantic_slots(
            protected,
            self.codebook.payload_bits,
            self.codebook.secret,
        )
        pair_indices = carrier_pairs(protected)
        self.last_fingerprint_slots = slots.detach().cpu()
        self.last_fingerprint_carrier_pairs = pair_indices.detach().cpu()
        gate = self._fingerprint_gate(original, protected)
        fingerprinted = self.fingerprint_encoder.encode(
            protected,
            self.codebook.codeword(user_id, device=protected.device),
            slots,
            risk=gate,
            preserve_top1=True,
            carrier_pair_indices=pair_indices,
        )
        if stat:
            self.call_count += batch_size
            self.queries.append(
                (
                    original.cpu().detach().numpy(),
                    fingerprinted.cpu().detach().numpy(),
                )
            )

        if return_origin:
            return fingerprinted, original
        return fingerprinted

    def reset_user_session(self, user_id: str) -> None:
        """Retained for API compatibility; semantic slots have no session state."""
        del user_id
