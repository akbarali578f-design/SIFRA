"""PyTorch EWE training with explicit trigger/target representation mixing.

The original NeurHT port fed ordinary class labels to SNNL. EWE instead uses
binary membership labels for a balanced batch containing patched source-class
samples and genuine target-class samples, while both receive the target class
for cross entropy. This is the construction used by the original EWE method.
"""

from __future__ import annotations

import os.path as osp
from contextlib import contextmanager
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

import sifra.utils.utils as knockoff_utils
from sifra.utils.watermark_triggers import apply_ewe_patch


@contextmanager
def frozen_batchnorm_stats(model: nn.Module):
    """Use stored BN statistics for a watermark-only forward pass."""
    states = []
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            states.append((module, module.training))
            module.eval()
    try:
        yield
    finally:
        for module, was_training in states:
            module.train(was_training)


def cxe_uniform(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.mean(dim=1) - torch.logsumexp(logits, dim=1)).mean()


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Match the clean victim posterior without propagating into the teacher."""
    temperature = float(temperature)
    if temperature <= 0.0:
        raise ValueError("distillation temperature must be positive")
    return F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits.detach() / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature * temperature)


def freeze_feature_prefix(model: nn.Module, layer_count: int) -> list[nn.Module]:
    """Freeze a VGG feature prefix and return modules kept in evaluation mode."""
    if layer_count < 0:
        raise ValueError("frozen feature layer count must be non-negative")
    if not hasattr(model, "_features"):
        raise TypeError("EWE feature freezing currently requires a CIFAR VGG model")
    frozen_modules = list(model._features.children())[:layer_count]
    for module in frozen_modules:
        module.requires_grad_(False)
        module.eval()
    return frozen_modules


def set_batchnorm_eval(model: nn.Module) -> None:
    """Keep pretrained BatchNorm running statistics fixed during fine-tuning."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def soft_nearest_neighbor_loss(
    features: torch.Tensor,
    membership: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Return SNNL after excluding each sample from its own neighborhood."""
    features = F.normalize(features.flatten(1), p=2, dim=1)
    similarity = features @ features.t()
    count = similarity.shape[0]
    eye = torch.eye(count, dtype=torch.bool, device=similarity.device)
    logits = similarity / max(float(temperature), 1e-6)
    logits = logits.masked_fill(eye, float("-inf"))

    same = membership[:, None].eq(membership[None, :]) & ~eye
    valid = same.any(dim=1)
    if not valid.any():
        return features.sum() * 0.0
    numerator = torch.logsumexp(logits.masked_fill(~same, float("-inf")), dim=1)
    denominator = torch.logsumexp(logits, dim=1)
    return -(numerator[valid] - denominator[valid]).mean()


def forward_vgg_features(
    model: nn.Module, inputs: torch.Tensor
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    if not hasattr(model, "_features") or not hasattr(model, "classifier"):
        raise TypeError("corrected EWE trainer currently requires a CIFAR VGG model")
    outputs = inputs
    pooled: list[torch.Tensor] = []
    for layer in model._features:
        outputs = layer(outputs)
        if isinstance(layer, nn.MaxPool2d):
            pooled.append(outputs)
    logits = model.classifier(outputs.flatten(1))
    return logits, pooled[-3:]


def make_watermark_batch(
    source_inputs: torch.Tensor,
    target_inputs: torch.Tensor,
    target: int,
    patch_start: int,
    patch_size: int,
    patch_value: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pair_count = min(source_inputs.shape[0], target_inputs.shape[0])
    if pair_count < 2:
        raise ValueError("EWE watermark batch requires at least two pairs")
    triggers = apply_ewe_patch(
        source_inputs[:pair_count], patch_start, patch_size, patch_value
    )
    genuine_targets = target_inputs[:pair_count]
    watermark_inputs = torch.cat((triggers, genuine_targets), dim=0)
    ce_targets = torch.full(
        (2 * pair_count,), target, dtype=torch.long, device=source_inputs.device
    )
    membership = torch.cat(
        (
            torch.ones(pair_count, device=source_inputs.device),
            torch.zeros(pair_count, device=source_inputs.device),
        )
    )
    return watermark_inputs, ce_targets, membership


def train_step(
    model: nn.Module,
    train_loader: DataLoader,
    train_loader_oe: DataLoader | None,
    watermark_source_loader: DataLoader,
    watermark_target_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    teacher_model: nn.Module | None,
    frozen_modules: list[nn.Module],
    freeze_batchnorm_stats: bool,
    epoch: int,
    device: torch.device,
    *,
    log_interval: int,
    oe_lamb: float,
    watermark_target: int,
    watermark_ce_lamb: float,
    watermark_interval: int,
    watermark_scale: float,
    distillation_lamb: float,
    distillation_temperature: float,
    ewe_lamb: float,
    ewe_temperature: float,
    patch_start: int,
    patch_size: int,
    patch_value: float,
) -> tuple[float, float]:
    model.train()
    for module in frozen_modules:
        module.eval()
    if freeze_batchnorm_stats:
        set_batchnorm_eval(model)
    if teacher_model is not None:
        teacher_model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    oe_iterator = iter(train_loader_oe) if train_loader_oe is not None else None
    source_iterator = iter(watermark_source_loader)
    target_iterator = iter(watermark_target_loader)

    for batch_index, (inputs, targets) in enumerate(train_loader):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        oe_loss = inputs.new_zeros(())
        if oe_iterator is not None:
            try:
                oe_inputs, _ = next(oe_iterator)
            except StopIteration:
                oe_iterator = iter(train_loader_oe)
                oe_inputs, _ = next(oe_iterator)
            oe_inputs = oe_inputs.to(device, non_blocking=True)
            combined_logits = model(torch.cat((inputs, oe_inputs), dim=0))
            clean_logits = combined_logits[: inputs.shape[0]]
            oe_loss = cxe_uniform(combined_logits[inputs.shape[0] :])
        else:
            clean_logits = model(inputs)
        clean_loss = criterion(clean_logits, targets)
        distill = clean_loss.new_zeros(())
        if teacher_model is not None and distillation_lamb > 0.0:
            with torch.no_grad():
                teacher_logits = teacher_model(inputs)
            distill = distillation_loss(
                clean_logits, teacher_logits, distillation_temperature
            )

        watermark_ce = clean_loss.new_zeros(())
        snnl = clean_loss.new_zeros(())
        if watermark_scale > 0.0 and batch_index % watermark_interval == 0:
            try:
                source_inputs, _ = next(source_iterator)
            except StopIteration:
                source_iterator = iter(watermark_source_loader)
                source_inputs, _ = next(source_iterator)
            try:
                target_inputs, _ = next(target_iterator)
            except StopIteration:
                target_iterator = iter(watermark_target_loader)
                target_inputs, _ = next(target_iterator)
            watermark_inputs, watermark_targets, membership = make_watermark_batch(
                source_inputs.to(device, non_blocking=True),
                target_inputs.to(device, non_blocking=True),
                watermark_target,
                patch_start,
                patch_size,
                patch_value,
            )
            with frozen_batchnorm_stats(model):
                watermark_logits, feature_maps = forward_vgg_features(
                    model, watermark_inputs
                )
            watermark_ce = criterion(watermark_logits, watermark_targets)
            snnl = torch.stack(
                [
                    soft_nearest_neighbor_loss(
                        feature, membership, ewe_temperature
                    )
                    for feature in feature_maps
                ]
            ).mean()

        # Maximizing SNNL mixes trigger and target representations.
        loss = (
            clean_loss
            + oe_lamb * oe_loss
            + distillation_lamb * distill
            + watermark_scale * watermark_ce_lamb * watermark_ce
            - watermark_scale * ewe_lamb * snnl
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * targets.size(0)
        correct += clean_logits.argmax(dim=1).eq(targets).sum().item()
        total += targets.size(0)
        if (batch_index + 1) % log_interval == 0:
            print(
                "[Train] Epoch: {} [{}/{}] Loss={:.5f} CE={:.5f} "
                "KD={:.5f} WM_CE={:.5f} SNNL={:.5f} Acc={:.2f}%".format(
                    epoch,
                    total,
                    len(train_loader.dataset),
                    loss.item(),
                    clean_loss.item(),
                    distill.item(),
                    watermark_ce.item(),
                    snnl.item(),
                    100.0 * correct / total,
                )
            )
    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def test_step(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        loss_sum += criterion(logits, targets).item() * targets.size(0)
        correct += logits.argmax(dim=1).eq(targets).sum().item()
        total += targets.size(0)
    accuracy = 100.0 * correct / total
    print(f"[Test] Epoch: {epoch} Loss={loss_sum / total:.6f} Acc={accuracy:.2f}%")
    return loss_sum / total, accuracy


@torch.no_grad()
def watermark_success_rate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_class: int,
    patch_start: int,
    patch_size: int,
    patch_value: float,
) -> float:
    model.eval()
    successes = 0
    total = 0
    for inputs, _ in loader:
        inputs = apply_ewe_patch(
            inputs.to(device, non_blocking=True),
            patch_start,
            patch_size,
            patch_value,
        )
        successes += model(inputs).argmax(dim=1).eq(target_class).sum().item()
        total += inputs.shape[0]
    if total == 0:
        raise RuntimeError("EWE held-out trigger set is empty")
    return successes / total


def train_model(
    model: nn.Module,
    out_path: str,
    trainset,
    trainset_OE=None,
    watermark_source_set=None,
    watermark_target_set=None,
    testset=None,
    testset_OE=None,
    teacher_model=None,
    device=None,
    batch_size: int = 64,
    num_workers: int = 4,
    lr: float = 0.01,
    momentum: float = 0.5,
    lr_step: int = 10,
    lr_gamma: float = 0.5,
    resume=None,
    epochs: int = 100,
    log_interval: int = 50,
    criterion_train=None,
    criterion_test=None,
    optimizer=None,
    scheduler=None,
    **kwargs,
):
    del testset_OE
    device = device or torch.device("cuda")
    knockoff_utils.create_dir(out_path)
    loader_args = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(trainset, shuffle=True, **loader_args)
    test_loader = DataLoader(testset, shuffle=False, **loader_args)
    oe_loader = (
        DataLoader(trainset_OE, shuffle=True, **loader_args)
        if trainset_OE is not None
        else None
    )
    if watermark_source_set is None or watermark_target_set is None:
        raise ValueError("EWE requires source and target watermark datasets")
    watermark_batch_size = max(2, batch_size // 2)
    watermark_loader_args = dict(
        batch_size=watermark_batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        shuffle=True,
        drop_last=True,
    )
    watermark_source_loader = DataLoader(
        watermark_source_set, **watermark_loader_args
    )
    watermark_target_loader = DataLoader(
        watermark_target_set, **watermark_loader_args
    )
    frozen_modules = freeze_feature_prefix(
        model, int(kwargs.get("freeze_feature_layers", 24))
    )
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise ValueError("EWE configuration froze every model parameter")
    print(
        "[EWE] frozen feature modules: {}; trainable parameters: {}".format(
            len(frozen_modules),
            sum(parameter.numel() for parameter in trainable_parameters),
        )
    )

    source_class = int(kwargs.get("watermark_source", 4))
    test_labels = getattr(testset, "targets", None)
    if test_labels is None:
        raise TypeError("EWE validation requires a dataset with targets")
    source_test_indices = [
        index for index, label in enumerate(test_labels) if int(label) == source_class
    ]
    source_test_loader = DataLoader(
        torch.utils.data.Subset(testset, source_test_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    criterion_train = criterion_train or nn.CrossEntropyLoss()
    criterion_test = criterion_test or nn.CrossEntropyLoss()
    optimizer = optimizer or optim.SGD(
        trainable_parameters, lr=lr, momentum=momentum, weight_decay=5e-4
    )
    scheduler = scheduler or optim.lr_scheduler.StepLR(
        optimizer, step_size=lr_step, gamma=lr_gamma
    )

    start_epoch = 1
    best_accuracy = -1.0
    best_qualified_accuracy = -1.0
    best_pareto_score = float("-inf")
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_accuracy = float(checkpoint["best_acc"])

    log_path = osp.join(out_path, "train.log.tsv")
    if not osp.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as stream:
            stream.write("epoch\tsplit\tloss\taccuracy\tbest_accuracy\twatermark_wsr\n")
    checkpoint_path = osp.join(out_path, "checkpoint.pth.tar")
    best_clean_path = osp.join(out_path, "checkpoint.best_clean.pth.tar")
    last_path = osp.join(out_path, "checkpoint.last.pth.tar")
    pareto_path = osp.join(out_path, "checkpoint.best_pareto.pth.tar")

    for epoch in range(start_epoch, epochs + 1):
        warmup_epochs = int(kwargs.get("watermark_warmup_epochs", 1))
        ramp_epochs = max(1, int(kwargs.get("watermark_ramp_epochs", 4)))
        watermark_scale = min(
            1.0,
            max(0.0, (epoch - warmup_epochs) / float(ramp_epochs)),
        )
        print(
            f"[Watermark schedule] Epoch: {epoch} scale={watermark_scale:.3f}"
        )
        train_loss, train_accuracy = train_step(
            model,
            train_loader,
            oe_loader,
            watermark_source_loader,
            watermark_target_loader,
            criterion_train,
            optimizer,
            teacher_model,
            frozen_modules,
            bool(kwargs.get("freeze_batchnorm_stats", False)),
            epoch,
            device,
            log_interval=log_interval,
            oe_lamb=float(kwargs.get("oe_lamb", 0.0)),
            watermark_target=int(kwargs.get("watermark_target", 9)),
            watermark_ce_lamb=float(kwargs.get("watermark_ce_lamb", 1.0)),
            watermark_interval=int(kwargs.get("watermark_interval", 10)),
            watermark_scale=watermark_scale,
            distillation_lamb=float(kwargs.get("distillation_lamb", 3.0)),
            distillation_temperature=float(
                kwargs.get("distillation_temperature", 2.0)
            ),
            ewe_lamb=float(kwargs.get("ewe_lamb", 0.1)),
            ewe_temperature=float(kwargs.get("ewe_temperature", 8.0)),
            patch_start=int(kwargs.get("patch_start", 2)),
            patch_size=int(kwargs.get("patch_size", 5)),
            patch_value=float(kwargs.get("patch_value", 2.0)),
        )
        test_loss, test_accuracy = test_step(
            model, test_loader, criterion_test, device, epoch
        )
        victim_wsr = watermark_success_rate(
            model,
            source_test_loader,
            device,
            int(kwargs.get("watermark_target", 9)),
            int(kwargs.get("patch_start", 2)),
            int(kwargs.get("patch_size", 5)),
            float(kwargs.get("patch_value", 2.0)),
        )
        print(f"[Watermark] Epoch: {epoch} victim WSR={100.0 * victim_wsr:.2f}%")
        scheduler.step()
        state = {
            "epoch": epoch,
            "arch": model.__class__,
            "state_dict": model.state_dict(),
            "best_acc": test_accuracy,
            "watermark_wsr": victim_wsr,
            "optimizer": optimizer.state_dict(),
            "created_on": str(datetime.now()),
        }
        torch.save(state, last_path)
        if test_accuracy >= best_accuracy:
            best_accuracy = test_accuracy
            torch.save(state, best_clean_path)
            if best_qualified_accuracy < 0.0:
                torch.save(state, checkpoint_path)
        minimum_wsr = float(kwargs.get("minimum_victim_wsr", 0.8))
        minimum_accuracy = float(kwargs.get("minimum_victim_accuracy", 88.0))
        accuracy_fraction = test_accuracy / 100.0
        pareto_score = min(accuracy_fraction / (minimum_accuracy / 100.0), 1.0)
        pareto_score += min(victim_wsr / minimum_wsr, 1.0)
        if pareto_score > best_pareto_score:
            best_pareto_score = pareto_score
            state["pareto_score"] = pareto_score
            torch.save(state, pareto_path)
        qualifies = victim_wsr >= minimum_wsr and test_accuracy >= minimum_accuracy
        if qualifies and test_accuracy >= best_qualified_accuracy:
            best_qualified_accuracy = test_accuracy
            torch.save(state, checkpoint_path)
            print(
                f"[Checkpoint] selected epoch {epoch}: "
                f"Acc={test_accuracy:.2f}%, WSR={100.0 * victim_wsr:.2f}%"
            )
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(
                f"{epoch}\ttrain\t{train_loss}\t{train_accuracy}\t{best_accuracy}\t{victim_wsr}\n"
            )
            stream.write(
                f"{epoch}\ttest\t{test_loss}\t{test_accuracy}\t{best_accuracy}\t{victim_wsr}\n"
            )
    return model, test_accuracy
