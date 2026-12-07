"""Core fingerprint encoding and attribution primitives for SIFRA.

The module is independent of NeurHT so its statistical behavior can be tested
on CPU before it is wired into the HoneyTunnel black-box wrapper.
"""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass
from typing import Iterable, Mapping

import torch


class FingerprintCodebook:
    """Generate reproducible user-specific binary codewords from a secret key."""

    def __init__(self, secret: bytes | str, payload_bits: int = 32):
        if payload_bits < 8:
            raise ValueError("payload_bits must be at least 8")
        if isinstance(secret, str):
            secret = secret.encode("utf-8")
        if not secret:
            raise ValueError("secret must not be empty")
        self.secret = secret
        self.payload_bits = payload_bits

    def codeword(self, user_id: str, *, device: torch.device | None = None) -> torch.Tensor:
        if not user_id:
            raise ValueError("user_id must not be empty")

        required_bytes = (self.payload_bits + 7) // 8
        material = bytearray()
        counter = 0
        while len(material) < required_bytes:
            message = f"SIFRA-v1:{user_id}:{counter}".encode("utf-8")
            material.extend(hmac.new(self.secret, message, hashlib.sha256).digest())
            counter += 1

        bits = []
        for value in material:
            bits.extend(1 if value & (1 << shift) else -1 for shift in range(7, -1, -1))
        return torch.tensor(bits[: self.payload_bits], dtype=torch.float32, device=device)


@dataclass(frozen=True)
class FingerprintEvidence:
    score: float
    agreement: float
    p_value: float
    trials: int


@dataclass(frozen=True)
class AttributionResult:
    user_id: str | None
    evidence: Mapping[str, FingerprintEvidence]
    accepted: bool
    score_gap: float


def sequential_slots(
    batch_size: int,
    payload_bits: int,
    *,
    query_offset: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Map session query positions to repeated fingerprint bit positions."""
    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    if payload_bits <= 0:
        raise ValueError("payload_bits must be positive")
    return (torch.arange(batch_size, device=device) + query_offset) % payload_bits


def semantic_slots(
    probabilities: torch.Tensor,
    payload_bits: int,
    secret: bytes | str,
) -> torch.Tensor:
    """Assign an order-independent slot from the response's Top-3 semantics.

    The Top-1 class and the unordered pair of strongest secondary classes
    define a stable semantic region. A keyed hash maps that region to a payload
    bit, preventing the slot schedule from being inferred without the service
    secret while remaining learnable from query semantics.
    """
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape [batch, classes]")
    if probabilities.shape[1] < 3:
        raise ValueError("at least three classes are required for semantic slots")
    if payload_bits <= 0:
        raise ValueError("payload_bits must be positive")
    if isinstance(secret, str):
        secret = secret.encode("utf-8")
    if not secret:
        raise ValueError("secret must not be empty")

    top3 = probabilities.topk(3, dim=1).indices.detach().cpu()
    secondary = top3[:, 1:3].sort(dim=1).values
    triples = torch.stack((top3[:, 0], secondary[:, 0], secondary[:, 1]), dim=1)
    slots = []
    for top1, secondary_a, secondary_b in triples.tolist():
        message = f"SIFRA-slot-v1:{top1}:{secondary_a}:{secondary_b}".encode("ascii")
        digest = hmac.new(secret, message, hashlib.sha256).digest()
        slots.append(int.from_bytes(digest[:8], "big") % payload_bits)
    return torch.tensor(slots, dtype=torch.long, device=probabilities.device)


def carrier_pairs(probabilities: torch.Tensor) -> torch.Tensor:
    """Return canonically ordered carrier-class IDs for each response."""
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape [batch, classes]")
    num_classes = probabilities.shape[1]
    if num_classes < 3:
        raise ValueError("at least three classes are required for Top-1-preserving encoding")

    top1 = probabilities.argmax(dim=1)
    secondary_scores = probabilities.clone()
    secondary_scores.scatter_(1, top1.unsqueeze(1), -1.0)
    pair = secondary_scores.topk(2, dim=1).indices
    # Class-id order, rather than probability order, defines the bit sign.
    # The verifier can therefore recover the same orientation after encoding.
    return pair.sort(dim=1).values


def _resolve_carrier_pairs(
    probabilities: torch.Tensor,
    pair_indices: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if pair_indices is None:
        pair_indices = carrier_pairs(probabilities)
    else:
        pair_indices = pair_indices.to(device=probabilities.device, dtype=torch.long)
        if pair_indices.shape != (probabilities.shape[0], 2):
            raise ValueError("carrier_pairs must have shape [batch, 2]")
        if pair_indices.numel() and (
            pair_indices.min() < 0 or pair_indices.max() >= probabilities.shape[1]
        ):
            raise ValueError("carrier class index is outside the posterior")
        if (pair_indices[:, 0] == pair_indices[:, 1]).any():
            raise ValueError("carrier classes must be distinct")
        pair_indices = pair_indices.sort(dim=1).values
    return pair_indices[:, 0], pair_indices[:, 1]


class PosteriorFingerprintEncoder:
    """Embed a code bit into two secondary posterior components."""

    def __init__(self, mix_strength: float = 0.15, top1_margin: float = 1e-6):
        if not 0.0 <= mix_strength <= 1.0:
            raise ValueError("mix_strength must be in [0, 1]")
        if top1_margin < 0.0:
            raise ValueError("top1_margin must be non-negative")
        self.mix_strength = mix_strength
        self.top1_margin = top1_margin

    def encode(
        self,
        probabilities: torch.Tensor,
        codeword: torch.Tensor,
        slots: torch.Tensor,
        *,
        risk: torch.Tensor | None = None,
        preserve_top1: bool = True,
        carrier_pair_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if probabilities.ndim != 2:
            raise ValueError("probabilities must have shape [batch, classes]")
        if slots.shape != (probabilities.shape[0],):
            raise ValueError("slots must have shape [batch]")
        if codeword.ndim != 1:
            raise ValueError("codeword must be one-dimensional")
        if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
            raise ValueError("probabilities must be finite and non-negative")
        if not torch.allclose(
            probabilities.sum(dim=1),
            torch.ones(probabilities.shape[0], device=probabilities.device),
            atol=1e-5,
        ):
            raise ValueError("each posterior row must sum to one")

        slots = slots.to(device=probabilities.device, dtype=torch.long)
        codeword = codeword.to(device=probabilities.device, dtype=probabilities.dtype)
        if slots.numel() and (slots.min() < 0 or slots.max() >= codeword.numel()):
            raise ValueError("slot index is outside the codeword")

        if risk is None:
            risk = torch.ones(probabilities.shape[0], device=probabilities.device, dtype=probabilities.dtype)
        else:
            risk = risk.to(device=probabilities.device, dtype=probabilities.dtype)
            if risk.shape != (probabilities.shape[0],):
                raise ValueError("risk must have shape [batch]")
            risk = risk.clamp(0.0, 1.0)

        output = probabilities.clone()
        first, second = _resolve_carrier_pairs(output, carrier_pair_indices)
        rows = torch.arange(output.shape[0], device=output.device)
        first_prob = output[rows, first]
        second_prob = output[rows, second]
        pair_mass = first_prob + second_prob
        old_difference = first_prob - second_prob

        bit = codeword[slots].sign()
        bit = torch.where(bit == 0, torch.ones_like(bit), bit)
        required_margin = self.mix_strength * risk * pair_mass
        signed_old_difference = bit * old_difference
        signed_new_difference = torch.where(
            risk > 0,
            torch.maximum(signed_old_difference, required_margin),
            signed_old_difference,
        )
        new_difference = bit * signed_new_difference

        if preserve_top1:
            top1_prob = output.max(dim=1).values
            requested_cap = (top1_prob - self.top1_margin).clamp_min(0.0)
            # Conserving the pair mass requires a cap of at least half that
            # mass. This only relaxes the strict margin for near-tied classes.
            carrier_cap = torch.maximum(requested_cap, 0.5 * pair_mass)
            lower = torch.maximum(-pair_mass, pair_mass - 2.0 * carrier_cap)
            upper = torch.minimum(pair_mass, 2.0 * carrier_cap - pair_mass)

            # Keep both carriers strictly above every non-carrier secondary
            # class whenever the conserved pair mass permits it. Avoiding an
            # exact tie makes Top-k truncation deterministic across devices.
            excluded = torch.zeros_like(output, dtype=torch.bool)
            excluded.scatter_(1, output.argmax(dim=1, keepdim=True), True)
            excluded[rows, first] = True
            excluded[rows, second] = True
            other_secondary = output.masked_fill(excluded, -1.0).max(dim=1).values.clamp_min(0.0)
            carrier_headroom = (0.5 * pair_mass - other_secondary).clamp_min(0.0)
            strict_target = max(self.top1_margin, torch.finfo(output.dtype).eps)
            strict_margin = torch.minimum(
                torch.full_like(pair_mass, strict_target),
                0.5 * carrier_headroom,
            )
            carrier_floor = other_secondary + strict_margin
            lower = torch.maximum(lower, 2.0 * carrier_floor - pair_mass)
            upper = torch.minimum(upper, pair_mass - 2.0 * carrier_floor)
            new_difference = torch.maximum(lower, torch.minimum(upper, new_difference))

        output[rows, first] = 0.5 * (pair_mass + new_difference)
        output[rows, second] = 0.5 * (pair_mass - new_difference)
        return output


class FingerprintVerifier:
    """Decode a SIFRA fingerprint and attribute it to a candidate user."""

    def __init__(
        self,
        codebook: FingerprintCodebook,
        alpha: float = 1e-3,
        minimum_trials: int = 20,
        minimum_score_gap: float = 0.05,
    ):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if minimum_trials <= 0:
            raise ValueError("minimum_trials must be positive")
        if minimum_score_gap < 0.0:
            raise ValueError("minimum_score_gap must be non-negative")
        self.codebook = codebook
        self.alpha = alpha
        self.minimum_trials = minimum_trials
        self.minimum_score_gap = minimum_score_gap

    @staticmethod
    def _binomial_tail(successes: int, trials: int) -> float:
        if successes <= 0:
            return 1.0
        if successes > trials:
            return 0.0

        log_probability = (
            math.lgamma(trials + 1)
            - math.lgamma(successes + 1)
            - math.lgamma(trials - successes + 1)
            - trials * math.log(2.0)
        )
        probability = math.exp(log_probability)
        tail = probability
        for k in range(successes, trials):
            probability *= (trials - k) / (k + 1)
            tail += probability
        return min(1.0, tail)

    def evidence(
        self,
        probabilities: torch.Tensor,
        slots: torch.Tensor,
        user_id: str,
        *,
        carrier_pair_indices: torch.Tensor | None = None,
    ) -> FingerprintEvidence:
        if probabilities.ndim != 2 or probabilities.shape[0] != slots.numel():
            raise ValueError("probabilities and slots have incompatible shapes")
        slots = slots.to(device=probabilities.device, dtype=torch.long)
        first, second = _resolve_carrier_pairs(probabilities, carrier_pair_indices)
        rows = torch.arange(probabilities.shape[0], device=probabilities.device)
        first_prob = probabilities[rows, first]
        second_prob = probabilities[rows, second]
        observed = (first_prob - second_prob) / (first_prob + second_prob + 1e-12)

        codeword = self.codebook.codeword(user_id, device=probabilities.device)
        # Repeated observations of the same payload bit are correlated and
        # must not be counted as independent binomial trials. Average within
        # each occupied slot, then test over independent codeword positions.
        slot_sums = torch.zeros_like(codeword)
        slot_counts = torch.zeros_like(codeword)
        slot_sums.scatter_add_(0, slots, observed)
        slot_counts.scatter_add_(0, slots, torch.ones_like(observed))
        occupied = slot_counts > 0
        slot_observed = slot_sums[occupied] / slot_counts[occupied]
        expected = codeword[occupied]
        signed_evidence = expected * slot_observed
        agreements = int((signed_evidence > 0).sum().item())
        trials = int(occupied.sum().item())
        return FingerprintEvidence(
            score=float(signed_evidence.mean().item()),
            agreement=agreements / trials if trials else 0.0,
            p_value=self._binomial_tail(agreements, trials) if trials else 1.0,
            trials=trials,
        )

    def attribute(
        self,
        probabilities: torch.Tensor,
        slots: torch.Tensor,
        candidate_user_ids: Iterable[str],
        *,
        carrier_pair_indices: torch.Tensor | None = None,
    ) -> AttributionResult:
        evidence = {
            user_id: self.evidence(
                probabilities,
                slots,
                user_id,
                carrier_pair_indices=carrier_pair_indices,
            )
            for user_id in candidate_user_ids
        }
        if not evidence:
            return AttributionResult(user_id=None, evidence=evidence, accepted=False, score_gap=0.0)

        ranked_users = sorted(evidence, key=lambda user_id: evidence[user_id].score, reverse=True)
        best_user = ranked_users[0]
        best = evidence[best_user]
        runner_up_score = evidence[ranked_users[1]].score if len(ranked_users) > 1 else -1.0
        score_gap = best.score - runner_up_score
        familywise_alpha = self.alpha / len(evidence)
        accepted = (
            best.trials >= self.minimum_trials
            and best.score > 0.0
            and best.p_value <= familywise_alpha
            and score_gap >= self.minimum_score_gap
        )
        return AttributionResult(
            user_id=best_user if accepted else None,
            evidence=evidence,
            accepted=accepted,
            score_gap=score_gap,
        )
