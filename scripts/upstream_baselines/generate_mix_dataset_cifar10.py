from pathlib import Path
import sys


PROJECT_DIR = Path(__file__).resolve().parents[1]
if not (PROJECT_DIR / "defenses").is_dir():
    # This fallback also supports placing the script temporarily in the
    # repository root before moving it into scripts/.
    PROJECT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_DIR))

import torch

from sifra.datasets import CIFAR10, modelfamily_to_transforms


OUTPUT_PATH = PROJECT_DIR / "mix_dataset_cifar10.pt"
SAMPLES_PER_CLASS = 50


def main() -> None:
    transform = modelfamily_to_transforms["cifar"]["test"]
    dataset = CIFAR10(
        train=False,
        transform=transform,
        download=False,
    )

    class_4 = []
    class_6 = []

    for image, label in dataset:
        if label == 4 and len(class_4) < SAMPLES_PER_CLASS:
            class_4.append(image)
        elif label == 6 and len(class_6) < SAMPLES_PER_CLASS:
            class_6.append(image)

        if (
            len(class_4) == SAMPLES_PER_CLASS
            and len(class_6) == SAMPLES_PER_CLASS
        ):
            break

    if (
        len(class_4) != SAMPLES_PER_CLASS
        or len(class_6) != SAMPLES_PER_CLASS
    ):
        raise RuntimeError(
            "Insufficient CIFAR-10 samples: "
            f"class 4={len(class_4)}, class 6={len(class_6)}"
        )

    class_4_tensor = torch.stack(class_4)
    class_6_tensor = torch.stack(class_6)

    mixed = class_4_tensor.clone()
    mixed[:, :, 16:, 16:] = class_6_tensor[:, :, 16:, 16:]

    torch.save(mixed.cpu(), OUTPUT_PATH)

    loaded = torch.load(OUTPUT_PATH, map_location="cpu", weights_only=True)
    if loaded.shape != (SAMPLES_PER_CLASS, 3, 32, 32):
        raise RuntimeError(f"Unexpected saved tensor shape: {tuple(loaded.shape)}")
    if not torch.isfinite(loaded).all():
        raise RuntimeError("Saved tensor contains non-finite values")

    print(f"saved: {OUTPUT_PATH}")
    print(f"shape: {tuple(loaded.shape)}")
    print(f"dtype: {loaded.dtype}")
    print(f"finite: {bool(torch.isfinite(loaded).all())}")


if __name__ == "__main__":
    main()
