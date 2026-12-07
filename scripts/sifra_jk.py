"""Frozen-input verification (J) and upstream ablation (K) for SIFRA."""

from __future__ import annotations

import argparse
import os
import hashlib
import json
import random
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

SEEDS = (7, 42, 123)
SOURCES = ("tiny_train_unused", "tiny_val_unused")
MODES = ("raw", "raw_sifra", "honey", "honey_sifra")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_directory(root, pattern):
    matches = sorted(p for p in Path(root).glob(pattern) if p.is_dir())
    if len(matches) != 1:
        raise RuntimeError(f"Expected one directory for {pattern}, found {matches}. "
                           "Specify exact paths in jk_config.json; no newest-run guessing.")
    return str(matches[0].resolve())


def config(path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sifra.paths import resolve_config
    c = resolve_config(read_json(path))
    if c["seeds"] != list(SEEDS):
        raise ValueError("This protocol requires seeds 7, 42 and 123")
    if c["samples_per_source"] <= 0 or c["budget"] != 50000:
        raise ValueError("Invalid sample count or extraction budget")
    if not 0 < c["alpha"] < 1 or c["minimum_trials"] <= 0:
        raise ValueError("Invalid fixed verification thresholds")
    if c["candidate_count"] < 18 or c["minimum_score_gap"] < 0:
        raise ValueError("Invalid candidate count or score gap")
    return c


def initialize(args):
    root = args.root.resolve()
    if args.config.exists():
        raise FileExistsError(args.config)
    archived = {}
    base = root / "models/sifra_formal/group_A"
    for seed in SEEDS:
        archived[str(seed)] = {
            "raw": unique_directory(base, f"A1-nodefense-B50000-E30-S{seed}-*"),
            "honey": unique_directory(base, f"A2-honeytunnel-B50000-E30-S{seed}-*"),
            "sifra": unique_directory(base, f"A3-sifra-s0.20-B50000-E30-S{seed}-*"),
        }
    write_json(args.config, {
        "version": "SIFRA-JK-v1", "root": str(root), "seeds": list(SEEDS),
        "victim_dir": str(root / "models/victim/CIFAR10-vgg16_bn-native-formal-201879"),
        "archived": archived, "budget": 50000, "samples_per_source": 2000,
        "selection_seed": 20261008, "candidate_count": 1000,
        "secret": "${SIFRA_SECRET}", "user_id": "user-0017",
        "payload_bits": 40, "bits_per_class": 4, "mix_strength": 0.20,
        "alpha": 0.001, "minimum_trials": 30, "minimum_score_gap": 0.03,
        "batch_size": 32, "honey": {"pos": 10, "size": 5, "target_class": 9,
                                     "hard_label": 1},
        "training": {"epochs": 30, "batch_size": 32, "lr": 0.1,
                     "momentum": 0.5, "lr_step": 10, "lr_gamma": 0.5,
                     "pretrained": "imagenet"},
    })
    print(f"Created {args.config}. Review paths before submitting J0.")


def libraries():
    import numpy as np
    import torch
    from PIL import Image
    from sifra import datasets
    from sifra.victim.sifra_fingerprint_v2 import (
        FingerprintCodebook, FingerprintVerifier, PosteriorFingerprintEncoder,
        class_conditional_layout,
    )
    return np, torch, Image, datasets, FingerprintCodebook, FingerprintVerifier, \
        PosteriorFingerprintEncoder, class_conditional_layout


def seed_all(seed):
    np, torch, *_ = libraries()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    from sifra import config as cfg
    cfg.DEFAULT_SEED = seed


def load_samples(path, budget):
    _, torch, *_ = libraries()
    samples = torch.load(Path(path) / "transferset.pickle", map_location="cpu",
                         weights_only=False)
    if len(samples) != budget:
        raise RuntimeError(f"{path}: expected exactly {budget} stored samples")
    return samples


def image(value):
    np, torch, Image, *_ = libraries()
    if isinstance(value, (str, Path)):
        with Image.open(value) as im:
            return im.convert("RGB").copy()
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    a = np.asarray(value)
    if a.dtype != np.uint8:
        raise ValueError("Cannot certify raw-pixel identity of a float/normalized sample")
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[-1] != 3:
        a = a.transpose(1, 2, 0)
    return Image.fromarray(a).convert("RGB")


def tensor_hash(tensor):
    a = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str(a.shape).encode() + str(a.dtype).encode() + a.tobytes()).hexdigest()


def pixel_hash(im):
    return hashlib.sha256(str(im.size).encode() + im.convert("RGB").tobytes()).hexdigest()


def preflight(c):
    root = Path(c["root"])
    for name in ("sifra/adversary/train.py", "mix_dataset_cifar10.pt"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    for files in c["archived"].values():
        for directory in files.values():
            for name in ("transferset.pickle", "params_train.json", "params_transfer.json",
                         "checkpoint.50000.pth.tar"):
                if not (Path(directory) / name).is_file():
                    raise FileNotFoundError(Path(directory) / name)
    for name in ("params.json", "checkpoint.pth.tar"):
        if not (Path(c["victim_dir"]) / name).is_file():
            raise FileNotFoundError(Path(c["victim_dir"]) / name)


def prepare(c):
    np, torch, _, datasets, *_ = libraries()
    preflight(c)
    out = Path(c["root"]) / "results/sifra_formal/group_J/holdout"
    if (out / "manifest.json").exists():
        raise FileExistsError("Frozen manifest already exists; do not resample after seeing results")
    tiny_transform = datasets.modelfamily_to_transforms["tinyimagenet"]["test"]
    cifar_transform = datasets.modelfamily_to_transforms["cifar"]["test"]
    pixels, tensors, audit = set(), set(), []
    for seed, files in c["archived"].items():
        for mode, directory in files.items():
            samples = load_samples(directory, c["budget"])
            for raw, _ in samples:
                im = image(raw)
                pixels.add(pixel_hash(im))
                tensors.add(tensor_hash(tiny_transform(im)))
            audit.append({"seed": seed, "mode": mode, "directory": directory,
                          "transferset_sha256": file_hash(Path(directory) / "transferset.pickle"),
                          "checkpoint_sha256": file_hash(Path(directory) / "checkpoint.50000.pth.tar")})
            del samples
            print(f"Audited extraction inputs: seed={seed}, mode={mode}", flush=True)
    # The entire CIFAR train/test corpus is excluded, including checkpoint-selection inputs.
    for train in (True, False):
        ds = datasets.CIFAR10(train=train, transform=None)
        for raw, _ in ds:
            im = image(raw)
            pixels.add(pixel_hash(im))
            tensors.add(tensor_hash(tiny_transform(im)))
            tensors.add(tensor_hash(cifar_transform(im)))
        print(f"Audited CIFAR10 train={train}", flush=True)
    mixed = torch.load(Path(c["root"]) / "mix_dataset_cifar10.pt",
                       map_location="cpu", weights_only=True)
    if not isinstance(mixed, torch.Tensor) or mixed.ndim != 4:
        raise ValueError("Expected mix_dataset_cifar10.pt to contain a 4D tensor")
    for value in mixed:
        tensors.add(tensor_hash(value.float()))
    out.mkdir(parents=True, exist_ok=True)
    source_reports = {}
    selected_pixels, selected_tensors = set(), set()
    for source, train in zip(SOURCES, (True, False)):
        ds = datasets.TinyImageNet200(train=train, transform=None)
        order = np.random.default_rng(c["selection_seed"]).permutation(len(ds))
        inputs, indices, phashes, thashes = [], [], [], []
        excluded = 0
        for index in order:
            raw, _ = ds[int(index)]
            im = image(raw)
            tensor = tiny_transform(im).float()
            ph, th = pixel_hash(im), tensor_hash(tensor)
            if ph in pixels or th in tensors or ph in selected_pixels or th in selected_tensors:
                excluded += 1
                continue
            inputs.append(tensor)
            indices.append(int(index))
            phashes.append(ph)
            thashes.append(th)
            selected_pixels.add(ph)
            selected_tensors.add(th)
            if len(inputs) == c["samples_per_source"]:
                break
        if len(inputs) != c["samples_per_source"]:
            raise RuntimeError(f"Insufficient independent inputs for {source}: {len(inputs)}")
        path = out / f"{source}.pt"
        torch.save({"inputs": torch.stack(inputs), "indices": indices,
                    "pixel_sha256": phashes, "tensor_sha256": thashes}, path)
        source_reports[source] = {"count": len(inputs), "path": str(path),
                                  "sha256": file_hash(path), "excluded_during_selection": excluded}
    manifest = {"version": "SIFRA-J-holdout-v1", "config_sha256": file_hash(CONFIG_PATH),
                "selection_seed": c["selection_seed"], "sources": source_reports,
                "extraction_files": audit, "cifar_train_and_test_excluded": True,
                "mix_dataset_sha256": file_hash(Path(c["root"]) / "mix_dataset_cifar10.pt"),
                "victim_sha256": file_hash(Path(c["victim_dir"]) / "checkpoint.pth.tar"),
                "known_input_overlap": 0,
                "scope": "Exact raw-pixel and model-input duplicates excluded from archived "
                         "A1/A2/A3 transcripts and CIFAR train/test. Near duplicates, external "
                         "pretraining data and transformed HoneyTunnel augmentation overlap are "
                         "not certified. Both verification sources are TinyImageNet splits."}
    write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def holdout(c, source):
    _, torch, *_ = libraries()
    path = Path(c["root"]) / "results/sifra_formal/group_J/holdout/manifest.json"
    m = read_json(path)
    if m["config_sha256"] != file_hash(CONFIG_PATH):
        raise RuntimeError("Configuration changed after freezing holdout")
    entry = m["sources"][source]
    if file_hash(entry["path"]) != entry["sha256"]:
        raise RuntimeError("Holdout tensor hash mismatch")
    if file_hash(Path(c["victim_dir"]) / "checkpoint.pth.tar") != m["victim_sha256"]:
        raise RuntimeError("Victim checkpoint changed after holdout freezing")
    return torch.load(entry["path"], map_location="cpu", weights_only=False)["inputs"], m


def device():
    _, torch, *_ = libraries()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for J/K inference and training")
    return torch.device("cuda:0")


def model(directory, victim=False):
    _, torch, *_ = libraries()
    from sifra.models import zoo
    filename = "checkpoint.pth.tar" if victim else "checkpoint.50000.pth.tar"
    checkpoint = torch.load(Path(directory) / filename, map_location="cpu", weights_only=False)
    net = zoo.get_net("vgg16_bn", "cifar", num_classes=10)
    state = checkpoint["state_dict"]
    if state and all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}
    net.load_state_dict(state, strict=True)
    return net.to(device()).eval()


def reference(c, mode):
    if mode in ("raw", "raw_sifra"):
        return model(c["victim_dir"], victim=True), False
    from sifra.victim.honeytunnel_cifar10 import HoneyTunnel
    return HoneyTunnel.from_modeldir(c["victim_dir"], device=device(), **c["honey"]), True


def predictions(net, inputs, batch_size):
    _, torch, *_ = libraries()
    parts = []
    with torch.no_grad():
        for x in inputs.split(batch_size):
            parts.append(net(x.to(device())).softmax(1).cpu())
    return torch.cat(parts)


def verify(c, responses, slots, pairs, encoded):
    _, _, _, _, Codebook, Verifier, *_ = libraries()
    candidates = [f"user-{i:04d}" for i in range(c["candidate_count"])]
    result = Verifier(Codebook(c["secret"], c["payload_bits"]), alpha=c["alpha"],
                      minimum_trials=c["minimum_trials"],
                      minimum_score_gap=c["minimum_score_gap"]).attribute(
                          responses, slots, candidates, carrier_pair_indices=pairs)
    ranked = sorted(result.evidence, key=lambda u: result.evidence[u].score, reverse=True)
    return {"accepted": result.accepted, "attributed_user": result.user_id,
            "strict_correct": bool(encoded and result.accepted and result.user_id == c["user_id"]),
            "false_accept": bool(not encoded and result.accepted),
            "wrong_attribution": bool(encoded and result.accepted and result.user_id != c["user_id"]),
            "reference_user_rank": ranked.index(c["user_id"]) + 1,
            "rank1_correct": bool(encoded and ranked[0] == c["user_id"]),
            "score_gap": result.score_gap,
            "reference_user_evidence": asdict(result.evidence[c["user_id"]]),
            "top_candidates": [{"user_id": u, **asdict(result.evidence[u])} for u in ranked[:10]]}


def k_directory(c, seed, mode):
    return Path(c["root"]) / f"models/sifra_formal/group_K/K-{mode}-S{seed}"


def task_metrics(c, substitute):
    _, torch, _, datasets, *_ = libraries()
    from torch.utils.data import DataLoader
    ds = datasets.CIFAR10(train=False,
                          transform=datasets.modelfamily_to_transforms["cifar"]["test"])
    victim = model(c["victim_dir"], victim=True)
    correct, same, total = 0, 0, 0
    with torch.no_grad():
        for inputs, labels in DataLoader(ds, batch_size=128, shuffle=False, num_workers=4):
            inputs = inputs.to(device())
            pred = substitute(inputs).argmax(1).cpu()
            baseline = victim(inputs).argmax(1).cpu()
            correct += int((pred == labels).sum())
            same += int((pred == baseline).sum())
            total += len(labels)
    return {"test_accuracy": correct / total, "victim_fidelity": same / total,
            "test_samples": total, "dataset": "CIFAR10 test",
            "scope": "Auxiliary utility on the historical test set, NOT held-out attribution inputs."}


def verify_job(c, seed, source, mode, group):
    np, torch, _, _, Codebook, _, Encoder, layout = libraries()
    seed_all(seed)
    inputs, manifest = holdout(c, source)
    encoded = mode.endswith("sifra") or mode == "sifra"
    directory = (Path(c["archived"][str(seed)][mode]) if group == "J"
                 else k_directory(c, seed, mode))
    if group == "J":
        entry = next(e for e in manifest["extraction_files"]
                     if e["seed"] == str(seed) and e["mode"] == mode)
        if file_hash(directory / "checkpoint.50000.pth.tar") != entry["checkpoint_sha256"]:
            raise RuntimeError("Archived checkpoint changed after freezing holdout")
    if group == "K":
        preparation = read_json(directory / "jk_preparation.json")
        if preparation["config_sha256"] != file_hash(CONFIG_PATH):
            raise RuntimeError("K model/configuration mismatch")
    ref, honey = reference(c, "honey" if mode == "sifra" else mode)
    refs, outputs = [], []
    codebook = Codebook(c["secret"], c["payload_bits"])
    encoder = Encoder(c["mix_strength"], top1_margin=1e-6)
    with torch.no_grad():
        for x in inputs.split(c["batch_size"]):
            if honey:
                base, raw = ref(x.to(device()), stat=False, return_origin=True)
            else:
                base = raw = ref(x.to(device())).softmax(1)
            slots, pairs = layout(base, c["payload_bits"], c["secret"],
                                  bits_per_class=c["bits_per_class"])
            risk = (0.20 + 0.80 * 0.5 * (base - raw).abs().sum(1)).clamp(0, 1) \
                if group == "J" else torch.ones(len(x), device=base.device)
            out = encoder.encode(base, codebook.codeword(c["user_id"], device=base.device),
                                 slots, carrier_pair_indices=pairs, risk=risk) if encoded else base
            refs.append(base.cpu())
            outputs.append(out.cpu())
    del ref
    torch.cuda.empty_cache()
    reference_probs = torch.cat(refs)
    api_outputs = torch.cat(outputs)
    slots, pairs = layout(reference_probs, c["payload_bits"], c["secret"],
                          bits_per_class=c["bits_per_class"])
    # Carrier allocation uses fresh provider responses, never substitute predictions or old metadata.
    net = model(directory)
    responses = predictions(net, inputs, c["batch_size"])
    report = {"version": "SIFRA-JK-v1", "group": group, "seed": seed,
              "source": source, "mode": mode, "model_dir": str(directory),
              "checkpoint_sha256": file_hash(directory / "checkpoint.50000.pth.tar"),
              "config_sha256": file_hash(CONFIG_PATH), "holdout_manifest_sha256":
              file_hash(Path(c["root"]) / "results/sifra_formal/group_J/holdout/manifest.json"),
              "samples": len(inputs), "candidate_count": c["candidate_count"],
              "alpha": c["alpha"], "minimum_trials": c["minimum_trials"],
              "minimum_score_gap": c["minimum_score_gap"],
              "class_counts": torch.bincount(reference_probs.argmax(1), minlength=10).tolist(),
              "occupied_slots": int(slots.unique().numel()),
              "utility": task_metrics(c, net),
              "substitute": verify(c, responses, slots, pairs, encoded),
              "fresh_api_sanity": verify(c, api_outputs, slots, pairs, encoded),
              "substitute_agreement_with_encoder_input": float(
                  (responses.argmax(1) == reference_probs.argmax(1)).float().mean()),
              "encoder_top1_agreement": float(
                  (api_outputs.argmax(1) == reference_probs.argmax(1)).float().mean()),
              "holdout_scope": manifest["scope"],
              "note": "Rejection and false acceptance are recorded, not treated as execution errors."}
    out = Path(c["root"]) / f"results/sifra_formal/group_{group}/{group}-{mode}-S{seed}-{source}.json"
    if out.exists():
        raise FileExistsError(out)
    write_json(out, report)
    print(json.dumps(report, indent=2))


def training_settings(path):
    p = read_json(Path(path) / "params_train.json")
    fields = ("epochs", "batch_size", "lr", "momentum", "lr_step", "lr_gamma", "pretrained")
    missing = set(fields) - p.keys()
    if missing:
        raise RuntimeError(f"Cannot certify archived training settings, missing {missing} in {path}")
    return {k: p[k] for k in fields}


def train_k(c, seed, mode):
    _, torch, _, _, Codebook, _, Encoder, layout = libraries()
    preflight(c)
    _, manifest = holdout(c, SOURCES[0])
    seed_all(seed)
    raw_dir = c["archived"][str(seed)]["raw"]
    honey_dir = c["archived"][str(seed)]["honey"]
    for directory in (raw_dir, honey_dir):
        entry = next(e for e in manifest["extraction_files"] if e["directory"] == directory)
        if file_hash(Path(directory) / "transferset.pickle") != entry["transferset_sha256"]:
            raise RuntimeError("Archived transfer set changed after freezing holdout")
        if file_hash(Path(directory) / "checkpoint.50000.pth.tar") != entry["checkpoint_sha256"]:
            raise RuntimeError("Archived checkpoint changed after freezing holdout")
        if training_settings(directory) != c["training"]:
            raise RuntimeError(f"Archived training differs from fixed K protocol: {directory}")
    raw = load_samples(raw_dir, c["budget"])
    honey = load_samples(honey_dir, c["budget"])
    for i, (a, b) in enumerate(zip(raw, honey)):
        if pixel_hash(image(a[0])) != pixel_hash(image(b[0])):
            raise RuntimeError(f"A1/A2 query order mismatch at index {i}; do not reuse these controls")
    directory = k_directory(c, seed, mode)
    if directory.exists():
        raise FileExistsError(f"{directory}: do not overwrite or silently resume a K run")
    directory.mkdir(parents=True)
    parent = raw_dir if mode.startswith("raw") else honey_dir
    samples = raw if mode.startswith("raw") else honey
    prep = {"seed": seed, "mode": mode, "source_dir": parent,
            "source_transferset_sha256": file_hash(Path(parent) / "transferset.pickle"),
            "config_sha256": file_hash(CONFIG_PATH), "rho": 1.0,
            "mix_strength": c["mix_strength"], "matched_query_order": True,
            "training": c["training"], "reused_checkpoint": not mode.endswith("sifra")}
    if not mode.endswith("sifra"):
        import shutil
        shutil.copy2(Path(parent) / "checkpoint.50000.pth.tar",
                     directory / "checkpoint.50000.pth.tar")
        shutil.copy2(Path(parent) / "params_train.json", directory / "params_train.json")
        write_json(directory / "jk_preparation.json", prep)
        return
    encoder = Encoder(c["mix_strength"], top1_margin=1e-6)
    codebook = Codebook(c["secret"], c["payload_bits"])
    new_samples = []
    preserved, l1_sum = 0, 0.0
    for start in range(0, len(samples), c["batch_size"]):
        batch = samples[start:start + c["batch_size"]]
        base = torch.stack([torch.as_tensor(x[1]) for x in batch]).float()
        slots, pairs = layout(base, c["payload_bits"], c["secret"],
                              bits_per_class=c["bits_per_class"])
        encoded = encoder.encode(base, codebook.codeword(c["user_id"]), slots,
                                 carrier_pair_indices=pairs, risk=torch.ones(len(batch)))
        preserved += int((base.argmax(1) == encoded.argmax(1)).sum())
        l1_sum += float((base - encoded).abs().sum())
        new_samples.extend((x[0], y) for x, y in zip(batch, encoded))
    if preserved != len(samples):
        raise RuntimeError("Encoder changed a top-1 prediction; stop before training")
    torch.save(new_samples, directory / "transferset.pickle")
    transfer_params = read_json(Path(parent) / "params_transfer.json")
    transfer_params["out_dir"] = str(directory)
    write_json(directory / "params_transfer.json", transfer_params)
    prep.update({"encoder_top1_agreement": preserved / len(samples),
                 "mean_encoder_l1": l1_sum / len(samples)})
    write_json(directory / "jk_preparation.json", prep)
    t = c["training"]
    backend = str(Path(c["root"]) / "sifra/adversary/train.py")
    launcher = ("import runpy,sys;from pathlib import Path;import sifra.config as cfg;"
                "cfg.DEFAULT_SEED=int(sys.argv[1]);p=str(Path(sys.argv[2]).resolve());"
                "sys.path.insert(0,str(Path(p).parent));sys.argv=[p]+sys.argv[3:];"
                "runpy.run_path(p,run_name='__main__')")
    command = [sys.executable, "-c", launcher, str(seed), backend, str(directory),
               "vgg16_bn", "CIFAR10", "--budgets", str(c["budget"]), "--device_id", "0",
               "--num_workers", "4", "--vic_dir", c["victim_dir"], "--semitrainweight", "0.0",
               "--semidataset", "TinyImageNet200", "--queryset", "TinyImageNet200"]
    for key in ("epochs", "batch_size", "lr", "momentum", "lr_step", "lr_gamma", "pretrained"):
        command.extend([f"--{key}", str(t[key])])
    print("Training:", command, flush=True)
    subprocess.run(command, cwd=c["root"], check=True)
    if not (directory / "checkpoint.50000.pth.tar").is_file():
        raise FileNotFoundError("Trainer did not write the expected checkpoint")


def summarize(c, group):
    root = Path(c["root"]) / f"results/sifra_formal/group_{group}"
    modes = ("raw", "sifra") if group == "J" else MODES
    rows = []
    for seed in SEEDS:
        for mode in modes:
            for source in SOURCES:
                path = root / f"{group}-{mode}-S{seed}-{source}.json"
                row = read_json(path)
                if row["config_sha256"] != file_hash(CONFIG_PATH):
                    raise RuntimeError(f"Mixed protocol in {path}")
                rows.append(row)
    summaries = []
    for mode in modes:
        for source in SOURCES:
            selected = [r for r in rows if r["mode"] == mode and r["source"] == source]
            summaries.append({"mode": mode, "source": source, "runs": len(selected),
                              "strict_correct": sum(r["substitute"]["strict_correct"] for r in selected),
                              "rank1_correct": sum(r["substitute"]["rank1_correct"] for r in selected),
                              "false_accepts": sum(r["substitute"]["false_accept"] for r in selected),
                              "wrong_attributions": sum(r["substitute"]["wrong_attribution"] for r in selected),
                              "mean_test_accuracy": sum(r["utility"]["test_accuracy"] for r in selected) / len(selected),
                              "mean_victim_fidelity": sum(r["utility"]["victim_fidelity"] for r in selected) / len(selected),
                              "accepted": sum(r["substitute"]["accepted"] for r in selected)})
    write_json(root / f"group_{group}_summary.json", {
        "group": group, "conditions": len(rows), "results": summaries,
        "note": "Three model seeds share the same frozen validation inputs. This is not "
                "a large-scale independent-model FAR estimate. K uses constant rho=1, "
                "not the original HoneyTunnel-dependent embedding schedule."})
    print(json.dumps(summaries, indent=2))


def main():
    global CONFIG_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("init", "preflight", "prepare", "verify-j",
                                         "train-k", "verify-k", "summary"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("scripts/jk_config.json"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument("--mode", choices=(*MODES, "sifra"))
    parser.add_argument("--group", choices=("J", "K"))
    args = parser.parse_args()
    CONFIG_PATH = args.config.resolve()
    if args.task == "init":
        initialize(args)
        return
    c = config(CONFIG_PATH)
    if args.task in ("preflight", "prepare"):
        (preflight if args.task == "preflight" else prepare)(c)
    elif args.task == "summary":
        if args.group is None:
            parser.error("summary requires --group")
        summarize(c, args.group)
    else:
        if args.seed is None or args.mode is None:
            parser.error("seed and mode required")
        if args.task == "train-k":
            if args.mode not in MODES:
                parser.error("invalid K mode")
            train_k(c, args.seed, args.mode)
        else:
            if args.source is None:
                parser.error("source required")
            group = "J" if args.task == "verify-j" else "K"
            if args.mode not in (("raw", "sifra") if group == "J" else MODES):
                parser.error("mode not valid for group")
            verify_job(c, args.seed, args.source, args.mode, group)


if __name__ == "__main__":
    main()
