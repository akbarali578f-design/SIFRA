"""Dataset-independent SIFRA posterior wrapper used by generalization studies."""

from __future__ import annotations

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


class UniversalSIFRA(Blackbox):
    """Embed SIFRA fingerprints without dataset- or architecture-specific state."""

    def __init__(
        self,
        *args,
        fingerprint_secret,
        default_user_id="anonymous",
        payload_bits=40,
        bits_per_class=4,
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
        self.bits_per_class = int(bits_per_class)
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
        return torch.where(
            uncertainty >= self.min_risk, gate, torch.zeros_like(gate)
        )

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
                stream.write(
                    "\t".join(str(value) for value in (self.call_count, *distances))
                    + "\n"
                )

    def __call__(
        self,
        query_input,
        stat=True,
        return_origin=False,
        *,
        user_id=None,
    ):
        TypeCheck.multiple_image_blackbox_input_tensor(query_input)
        user_id = self.default_user_id if user_id is None else user_id
        if not user_id:
            raise ValueError("user_id must not be empty")
        with torch.no_grad():
            logits = self.model(query_input.to(self.device))
            original = F.softmax(logits, dim=1)
            slots, pairs = class_conditional_layout(
                original,
                self.codebook.payload_bits,
                self.codebook.secret,
                bits_per_class=self.bits_per_class,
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
