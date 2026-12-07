"""Shared CIFAR watermark trigger construction for training and verification."""

from __future__ import annotations

import torch


def apply_ewe_patch(
    inputs: torch.Tensor,
    patch_start: int = 2,
    patch_size: int = 5,
    patch_value: float = 2.0,
) -> torch.Tensor:
    triggers = inputs.clone()
    end = patch_start + patch_size
    if triggers.ndim != 4:
        raise ValueError("EWE inputs must have shape [N, C, H, W]")
    if patch_start < 0 or patch_size <= 0:
        raise ValueError("invalid EWE patch coordinates")
    if end > triggers.shape[-2] or end > triggers.shape[-1]:
        raise ValueError("EWE patch lies outside the input image")
    triggers[:, :, patch_start:end, patch_start:end] = patch_value
    return triggers


def apply_composite_patch(
    source: torch.Tensor,
    carrier: torch.Tensor,
) -> torch.Tensor:
    if source.shape != carrier.shape:
        raise ValueError("Composite source and carrier shapes must match")
    triggers = source.clone()
    split = triggers.shape[-2] // 2
    triggers[..., split:, :] = carrier[..., split:, :]
    return triggers
