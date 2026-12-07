"""Train the CIFAR EWE baseline used by SIFRA Group A."""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import Subset

sys.path.append(os.getcwd())

import sifra.config as cfg
from sifra import datasets
from sifra.models import zoo
from sifra.utils import admis_ewe as model_utils


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an EWE-watermarked model")
    parser.add_argument("dataset")
    parser.add_argument("model_arch")
    parser.add_argument("-o", "--out_path", default=cfg.MODEL_DIR)
    parser.add_argument("-d", "--device_id", type=int, default=0)
    parser.add_argument("-b", "--batch_size", type=int, default=64)
    parser.add_argument("-e", "--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.5)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--lr_step", type=int, default=10)
    parser.add_argument("--lr_gamma", type=float, default=0.5)
    parser.add_argument("-w", "--num_workers", type=int, default=4)
    parser.add_argument("--train_subset", type=int, default=None)
    parser.add_argument("--pretrained", default=None)
    parser.add_argument("--weighted_loss", action="store_true", default=None)
    parser.add_argument("--oe_lamb", type=float, default=1.0)
    parser.add_argument("-doe", "--dataset_oe", default="SVHN")
    parser.add_argument("--watermark_source", type=int, default=4)
    parser.add_argument("--watermark_target", type=int, default=9)
    parser.add_argument("--watermark_fraction", type=float, default=0.10)
    parser.add_argument("--watermark_ce_lamb", type=float, default=1.0)
    parser.add_argument("--ewe_lamb", type=float, default=0.10)
    parser.add_argument("--watermark_interval", type=int, default=10)
    parser.add_argument("--watermark_warmup_epochs", type=int, default=1)
    parser.add_argument("--watermark_ramp_epochs", type=int, default=4)
    parser.add_argument("--distillation_lamb", type=float, default=3.0)
    parser.add_argument("--distillation_temperature", type=float, default=2.0)
    parser.add_argument("--freeze_feature_layers", type=int, default=24)
    parser.add_argument("--freeze_batchnorm_stats", action="store_true")
    parser.add_argument("--ewe_temperature", type=float, default=8.0)
    parser.add_argument("--patch_start", type=int, default=2)
    parser.add_argument("--patch_size", type=int, default=5)
    parser.add_argument("--patch_value", type=float, default=2.0)
    parser.add_argument("--minimum_victim_wsr", type=float, default=0.80)
    parser.add_argument("--minimum_victim_accuracy", type=float, default=88.0)
    args = parser.parse_args()
    params = vars(args)

    if not 0.0 < args.watermark_fraction <= 0.5:
        parser.error("--watermark_fraction must be in (0, 0.5]")
    if args.watermark_source == args.watermark_target:
        parser.error("watermark source and target must differ")
    if args.watermark_interval < 1:
        parser.error("--watermark_interval must be at least 1")
    if args.watermark_warmup_epochs < 0 or args.watermark_ramp_epochs < 1:
        parser.error("invalid watermark warmup/ramp configuration")
    if args.distillation_lamb < 0.0 or args.distillation_temperature <= 0.0:
        parser.error("invalid distillation configuration")
    if args.freeze_feature_layers < 0:
        parser.error("--freeze_feature_layers must be non-negative")

    if args.device_id >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    dataset_cls = getattr(datasets, args.dataset)
    modelfamily = datasets.dataset_to_modelfamily[args.dataset]
    transforms = datasets.modelfamily_to_transforms[modelfamily]
    full_trainset = dataset_cls(
        train=True, transform=transforms["train"], download=True
    )
    testset = dataset_cls(train=False, transform=transforms["test"], download=True)
    params["num_classes"] = len(full_trainset.classes)

    labels = np.asarray(full_trainset.targets)
    source_indices = np.flatnonzero(labels == args.watermark_source).tolist()
    target_indices = np.flatnonzero(labels == args.watermark_target).tolist()
    watermark_source_set = Subset(full_trainset, source_indices)
    watermark_target_set = Subset(full_trainset, target_indices)
    trainset = full_trainset

    if args.train_subset is not None:
        indices = np.random.choice(
            np.arange(len(trainset)), size=args.train_subset, replace=False
        )
        trainset = Subset(trainset, indices)

    trainset_oe = None
    testset_oe = None
    if args.oe_lamb > 0.0:
        oe_cls = getattr(datasets, args.dataset_oe)
        oe_family = datasets.dataset_to_modelfamily[args.dataset_oe]
        oe_transforms = datasets.modelfamily_to_transforms[oe_family]
        trainset_oe = oe_cls(
            train=True, transform=oe_transforms["train"], download=True
        )
        testset_oe = oe_cls(
            train=False, transform=oe_transforms["test"], download=True
        )

    model = zoo.get_net(
        args.model_arch,
        modelfamily,
        args.pretrained,
        num_classes=params["num_classes"],
    ).to(device)
    teacher_model = None
    if args.distillation_lamb > 0.0:
        if args.pretrained is None or args.pretrained == "imagenet":
            parser.error(
                "knowledge distillation requires --pretrained to reference the "
                "trusted clean victim checkpoint"
            )
        teacher_model = zoo.get_net(
            args.model_arch,
            modelfamily,
            args.pretrained,
            num_classes=params["num_classes"],
        ).to(device)
        teacher_model.eval()
        teacher_model.requires_grad_(False)

    os.makedirs(args.out_path, exist_ok=True)
    model_utils.train_model(
        model,
        trainset=trainset,
        trainset_OE=trainset_oe,
        watermark_source_set=watermark_source_set,
        watermark_target_set=watermark_target_set,
        testset=testset,
        testset_OE=testset_oe,
        teacher_model=teacher_model,
        device=device,
        **params,
    )

    params["created_on"] = str(datetime.now())
    with open(osp.join(args.out_path, "params.json"), "w", encoding="utf-8") as stream:
        json.dump(params, stream, indent=2)


if __name__ == "__main__":
    main()
