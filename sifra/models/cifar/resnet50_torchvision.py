"""A real torchvision ResNet-50 factory for CIFAR experiments.

The project-local ``cifar.resnet50`` denotes a small CIFAR ResNet-56.  This
separate factory is intentionally explicit so experimental records cannot
mislabel that network as an ImageNet ResNet-50.
"""

from typing import Optional, Union

import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50 as tv_resnet50


def resnet50_torchvision(
    pretrained: Optional[Union[str, bool]] = None,
    num_classes: int = 1000,
    **kwargs,
):
    """Build actual torchvision ResNet-50 and optionally replace its head."""
    # NeurHT passes this project-specific flag for substitutes.  It does not
    # apply to torchvision's model factory.
    kwargs.pop("rot_semi", None)

    if pretrained in (None, False):
        weights = None
    elif pretrained in (True, "imagenet"):
        weights = ResNet50_Weights.IMAGENET1K_V2
    else:
        raise ValueError(
            "resnet50_torchvision supports pretrained=None or "
            "pretrained='imagenet'; zoo.py loads local checkpoints"
        )

    model = tv_resnet50(weights=weights, **kwargs)
    if num_classes != 1000:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
