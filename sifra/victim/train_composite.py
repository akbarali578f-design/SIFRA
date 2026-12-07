"""Train the CIFAR Composite watermark baseline with a valid 32x32 trigger."""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import random
import sys
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, Subset

sys.path.append(os.getcwd())

import sifra.config as cfg
from sifra import datasets
from sifra.models import zoo
from sifra.utils import admis as model_utils


class CompositeWatermarkDataset(Dataset):
    def __init__(self, dataset, source_indices, carrier_indices, target_class=9):
        if len(source_indices) != len(carrier_indices):
            raise ValueError("source and carrier index lists must have equal length")
        self.dataset = dataset
        self.source_indices = source_indices
        self.carrier_indices = carrier_indices
        self.target_class = target_class

    def __len__(self):
        return len(self.source_indices)

    def __getitem__(self, index):
        source, _ = self.dataset[self.source_indices[index]]
        carrier, _ = self.dataset[self.carrier_indices[index]]
        trigger = source.clone()
        split = trigger.shape[-2] // 2
        trigger[:, split:, :] = carrier[:, split:, :]
        return trigger, self.target_class


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Composite-watermarked model")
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
    parser.add_argument("--watermark_carrier", type=int, default=6)
    parser.add_argument("--watermark_target", type=int, default=9)
    parser.add_argument("--watermark_samples", type=int, default=2000)
    args = parser.parse_args()
    params = vars(args)

    if args.device_id >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    dataset_cls = getattr(datasets, args.dataset)
    family = datasets.dataset_to_modelfamily[args.dataset]
    transforms = datasets.modelfamily_to_transforms[family]
    full_trainset = dataset_cls(train=True, transform=transforms["train"], download=True)
    testset = dataset_cls(train=False, transform=transforms["test"], download=True)
    params["num_classes"] = len(full_trainset.classes)

    labels = np.asarray(full_trainset.targets)
    source_indices = np.flatnonzero(labels == args.watermark_source).tolist()
    carrier_indices = np.flatnonzero(labels == args.watermark_carrier).tolist()
    if args.watermark_samples > min(len(source_indices), len(carrier_indices)):
        raise ValueError("requested more Composite samples than available class images")
    random.shuffle(source_indices)
    random.shuffle(carrier_indices)
    source_indices = source_indices[: args.watermark_samples]
    carrier_indices = carrier_indices[: args.watermark_samples]

    clean_trainset = full_trainset
    if args.train_subset is not None:
        clean_indices = np.random.choice(
            np.arange(len(full_trainset)), size=args.train_subset, replace=False
        )
        clean_trainset = Subset(full_trainset, clean_indices)
    watermark_set = CompositeWatermarkDataset(
        full_trainset,
        source_indices,
        carrier_indices,
        target_class=args.watermark_target,
    )
    trainset = ConcatDataset((clean_trainset, watermark_set))

    oe_cls = getattr(datasets, args.dataset_oe)
    oe_family = datasets.dataset_to_modelfamily[args.dataset_oe]
    oe_transforms = datasets.modelfamily_to_transforms[oe_family]
    trainset_oe = oe_cls(train=True, transform=oe_transforms["train"], download=True)
    testset_oe = oe_cls(train=False, transform=oe_transforms["test"], download=True)

    model = zoo.get_net(
        args.model_arch, family, args.pretrained, num_classes=params["num_classes"]
    ).to(device)
    model_poison = zoo.get_net(
        args.model_arch, family, args.pretrained, num_classes=params["num_classes"]
    ).to(device)

    os.makedirs(args.out_path, exist_ok=True)
    print(
        f"Composite watermark: samples={len(watermark_set)}, "
        f"split_row=16, source={args.watermark_source}, "
        f"carrier={args.watermark_carrier}, target={args.watermark_target}"
    )
    model_utils.train_model(
        model,
        trainset=trainset,
        trainset_OE=trainset_oe,
        testset=testset,
        testset_OE=testset_oe,
        model_poison=model_poison,
        device=device,
        **params,
    )

    params["created_on"] = str(datetime.now())
    params["composite_split_row"] = 16
    with open(osp.join(args.out_path, "params.json"), "w", encoding="utf-8") as stream:
        json.dump(params, stream, indent=2)


if __name__ == "__main__":
    main()
