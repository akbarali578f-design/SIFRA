"""Train the modern-architecture CIFAR-100 victim used by Group I."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from sifra import datasets
from sifra.models import zoo


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        loss_sum += criterion(logits, targets).item() * targets.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    return correct / total, loss_sum / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    set_seed(args.seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_path.mkdir(parents=True, exist_ok=True)

    family = datasets.dataset_to_modelfamily["CIFAR100"]
    transforms = datasets.modelfamily_to_transforms[family]
    train_set = datasets.CIFAR100(train=True, transform=transforms["train"])
    test_set = datasets.CIFAR100(train=False, transform=transforms["test"])
    if len(train_set.classes) != 100 or len(test_set.classes) != 100:
        raise RuntimeError("CIFAR100 dataset validation failed")

    loader_args = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, **loader_args)

    model = zoo.get_net(
        "resnet50_torchvision",
        "cifar",
        pretrained="imagenet",
        num_classes=100,
    ).to(device)
    optimizer = optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        correct = 0
        total = 0
        loss_sum = 0.0
        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * targets.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)
        scheduler.step()

        accuracy, test_loss = evaluate(model, test_loader, device)
        train_accuracy = correct / total
        print(
            "[Epoch {}/{}] train_loss={:.5f} train_acc={:.2f}% "
            "test_loss={:.5f} test_acc={:.2f}% lr={:.6f}".format(
                epoch,
                args.epochs,
                loss_sum / total,
                100.0 * train_accuracy,
                test_loss,
                100.0 * accuracy,
                optimizer.param_groups[0]["lr"],
            ),
            flush=True,
        )
        checkpoint = {
            "epoch": epoch,
            "best_acc": 100.0 * max(best_accuracy, accuracy),
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        torch.save(checkpoint, args.out_path / "checkpoint.last.pth.tar")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            checkpoint["best_acc"] = 100.0 * best_accuracy
            torch.save(checkpoint, args.out_path / "checkpoint.pth.tar")

    params = {
        "dataset": "CIFAR100",
        "model_arch": "resnet50_torchvision",
        "num_classes": 100,
        "pretrained": "imagenet",
        "seed": args.seed,
        "epochs": args.epochs,
        "best_acc": 100.0 * best_accuracy,
    }
    (args.out_path / "params.json").write_text(json.dumps(params, indent=2))
    print("best_acc={:.2f}%".format(100.0 * best_accuracy), flush=True)


if __name__ == "__main__":
    main()
