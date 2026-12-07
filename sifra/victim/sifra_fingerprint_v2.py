"""Class-conditional posterior fingerprinting primitives for SIFRA v2."""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass
from typing import Iterable, Mapping

import torch


class FingerprintCodebook:
    """Generate reproducible user-specific binary codewords from a secret."""

    def __init__(self, secret: bytes | str, payload_bits: int = 40):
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
            message = f"SIFRA-v2:{user_id}:{counter}".encode("utf-8")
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


def class_conditional_layout(
    probabilities: torch.Tensor,
    payload_bits: int,
    secret: bytes | str,
    *,
    bits_per_class: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stable multi-bit slots and disjoint carriers for each Top-1 class."""
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape [batch, classes]")
    num_classes = probabilities.shape[1]
    if bits_per_class <= 0:
        raise ValueError("bits_per_class must be positive")
    if 2 * bits_per_class > num_classes - 1:
        raise ValueError("not enough secondary classes for disjoint carrier pairs")
    required_bits = num_classes * bits_per_class
    if payload_bits != required_bits:
        raise ValueError(
            f"payload_bits must equal classes * bits_per_class ({required_bits})"
        )
    if isinstance(secret, str):
        secret = secret.encode("utf-8")
    if not secret:
        raise ValueError("secret must not be empty")

    layouts = []
    for top1_class in range(num_classes):
        candidates = [value for value in range(num_classes) if value != top1_class]
        candidates.sort(
            key=lambda value: hmac.new(
                secret,
                f"SIFRA-layout-v2:{top1_class}:{value}".encode("ascii"),
                hashlib.sha256,
            ).digest()
        )
        selected = torch.tensor(candidates[: 2 * bits_per_class], dtype=torch.long)
        layouts.append(selected.reshape(bits_per_class, 2).sort(dim=1).values)
    layout_table = torch.stack(layouts).to(probabilities.device)

    top1 = probabilities.argmax(dim=1)
    pairs = layout_table[top1]
    offsets = torch.arange(bits_per_class, device=probabilities.device)
    slots = top1.unsqueeze(1) * bits_per_class + offsets.unsqueeze(0)
    return slots.long(), pairs.long()


def _normalize_layout(
    probabilities: torch.Tensor,
    slots: torch.Tensor,
    carrier_pair_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape [batch, classes]")
    if slots.ndim != 2 or slots.shape[0] != probabilities.shape[0]:
        raise ValueError("slots must have shape [batch, bits]")
    pairs = carrier_pair_indices.to(device=probabilities.device, dtype=torch.long)
    if pairs.shape != (*slots.shape, 2):
        raise ValueError("carrier pairs must have shape [batch, bits, 2]")
    if pairs.numel() and (pairs.min() < 0 or pairs.max() >= probabilities.shape[1]):
        raise ValueError("carrier class index is outside the posterior")
    if (pairs[..., 0] == pairs[..., 1]).any():
        raise ValueError("carrier classes must be distinct")
    return slots.to(probabilities.device, dtype=torch.long), pairs.sort(dim=-1).values


class PosteriorFingerprintEncoder:
    """Embed several code bits into disjoint secondary posterior pairs."""

    def __init__(self, mix_strength: float = 0.40, top1_margin: float = 1e-6):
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
        carrier_pair_indices: torch.Tensor,
        risk: torch.Tensor | None = None,
        preserve_top1: bool = True,
    ) -> torch.Tensor:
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
        slots, pairs = _normalize_layout(probabilities, slots, carrier_pair_indices)
        codeword = codeword.to(device=probabilities.device, dtype=probabilities.dtype)
        if slots.numel() and (slots.min() < 0 or slots.max() >= codeword.numel()):
            raise ValueError("slot index is outside the codeword")

        top1 = probabilities.argmax(dim=1)
        if ((pairs == top1[:, None, None]).any(dim=-1)).any():
            raise ValueError("carrier pairs must not contain the Top-1 class")
        if risk is None:
            risk = torch.ones(
                probabilities.shape[0],
                device=probabilities.device,
                dtype=probabilities.dtype,
            )
        else:
            risk = risk.to(device=probabilities.device, dtype=probabilities.dtype)
            if risk.shape != (probabilities.shape[0],):
                raise ValueError("risk must have shape [batch]")
            risk = risk.clamp(0.0, 1.0)

        output = probabilities.clone()
        rows = torch.arange(output.shape[0], device=output.device)
        top1_prob = output[rows, top1]
        for bit_index in range(slots.shape[1]):
            first = pairs[:, bit_index, 0]
            second = pairs[:, bit_index, 1]
            first_prob = output[rows, first]
            second_prob = output[rows, second]
            pair_mass = first_prob + second_prob
            old_difference = first_prob - second_prob
            bit = codeword[slots[:, bit_index]].sign()
            bit = torch.where(bit == 0, torch.ones_like(bit), bit)
            required_margin = self.mix_strength * risk * pair_mass
            signed_difference = torch.where(
                risk > 0,
                torch.maximum(bit * old_difference, required_margin),
                bit * old_difference,
            )
            new_difference = bit * signed_difference
            if preserve_top1:
                cap = (top1_prob - self.top1_margin).clamp_min(0.0)
                cap = torch.maximum(cap, 0.5 * pair_mass)
                lower = torch.maximum(-pair_mass, pair_mass - 2.0 * cap)
                upper = torch.minimum(pair_mass, 2.0 * cap - pair_mass)
                new_difference = torch.maximum(lower, torch.minimum(upper, new_difference))
            output[rows, first] = 0.5 * (pair_mass + new_difference)
            output[rows, second] = 0.5 * (pair_mass - new_difference)
        return output


class FingerprintVerifier:
    """Aggregate repeated class-conditional evidence and attribute a user."""

    def __init__(
        self,
        codebook: FingerprintCodebook,
        alpha: float = 1e-3,
        minimum_trials: int = 30,
        minimum_score_gap: float = 0.03,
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
        probability = math.exp(
            math.lgamma(trials + 1)
            - math.lgamma(successes + 1)
            - math.lgamma(trials - successes + 1)
            - trials * math.log(2.0)
        )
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
        carrier_pair_indices: torch.Tensor,
    ) -> FingerprintEvidence:
        slots, pairs = _normalize_layout(probabilities, slots, carrier_pair_indices)
        rows = torch.arange(probabilities.shape[0], device=probabilities.device)[:, None]
        first_prob = probabilities[rows, pairs[..., 0]]
        second_prob = probabilities[rows, pairs[..., 1]]
        observed = (first_prob - second_prob) / (first_prob + second_prob + 1e-12)

        codeword = self.codebook.codeword(user_id, device=probabilities.device)
        flat_slots = slots.reshape(-1)
        flat_observed = observed.reshape(-1)
        slot_sums = torch.zeros_like(codeword)
        slot_counts = torch.zeros_like(codeword)
        slot_sums.scatter_add_(0, flat_slots, flat_observed)
        slot_counts.scatter_add_(0, flat_slots, torch.ones_like(flat_observed))
        occupied = slot_counts > 0
        slot_observed = slot_sums[occupied] / slot_counts[occupied]
        signed_evidence = codeword[occupied] * slot_observed
        agreements = int((signed_evidence > 0).sum().item())
        trials = int(occupied.sum().item())
        return FingerprintEvidence(
            score=float(signed_evidence.mean().item()) if trials else 0.0,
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
        carrier_pair_indices: torch.Tensor,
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
            return AttributionResult(None, evidence, False, 0.0)
        ranked = sorted(evidence, key=lambda value: evidence[value].score, reverse=True)
        best_user = ranked[0]
        best = evidence[best_user]
        runner_up = evidence[ranked[1]].score if len(ranked) > 1 else -1.0
        score_gap = best.score - runner_up
        accepted = (
            best.trials >= self.minimum_trials
            and best.score > 0.0
            and best.p_value <= self.alpha / len(evidence)
            and score_gap >= self.minimum_score_gap
        )
        return AttributionResult(
            best_user if accepted else None,
            evidence,
            accepted,
            score_gap,
        )
