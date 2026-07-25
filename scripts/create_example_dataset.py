from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image


def _make_dirs(root_dir: Path) -> None:
    for split in ["train", "val"]:
        (root_dir / "images" / split / "scene").mkdir(parents=True, exist_ok=True)
        (root_dir / "masks" / split / "scene").mkdir(parents=True, exist_ok=True)


def _make_sample(
    index: int, image_size: int, num_classes: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    image[..., 0] = (index * 17 + np.arange(image_size)[:, None]) % 256
    image[..., 1] = (index * 23 + np.arange(image_size)[None, :]) % 256
    image[..., 2] = rng.integers(0, 256, size=(image_size, image_size), dtype=np.uint8)

    mask = np.zeros((image_size, image_size), dtype=np.uint8)
    stripe = max(1, image_size // max(num_classes, 1))
    for cls in range(num_classes):
        y_start = cls * stripe
        y_end = image_size if cls == num_classes - 1 else min(image_size, (cls + 1) * stripe)
        mask[y_start:y_end, :] = cls

    return image, mask


def _save_split(
    root_dir: Path,
    split: str,
    count: int,
    image_size: int,
    num_classes: int,
    rng: np.random.Generator,
) -> None:
    for index in range(count):
        image, mask = _make_sample(
            index=index, image_size=image_size, num_classes=num_classes, rng=rng
        )
        name = f"sample_{index:04d}"

        Image.fromarray(image).save(root_dir / "images" / split / "scene" / f"{name}.png")
        Image.fromarray(mask).save(root_dir / "masks" / split / "scene" / f"{name}.png")


def _save_psiphi(root_dir: Path, num_classes: int) -> None:
    psiphi = np.linspace(0.95, 0.75, num_classes, dtype=np.float32)
    np.save(root_dir / "psiphi.npy", psiphi)


def main() -> None:
    parser = ArgumentParser(description="Create example standard_pairs dataset for usimgen")
    parser.add_argument("--root-dir", type=Path, default=Path("datasets/example"))
    parser.add_argument("--train-count", type=int, default=8)
    parser.add_argument("--val-count", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    _make_dirs(args.root_dir)
    _save_split(
        root_dir=args.root_dir,
        split="train",
        count=args.train_count,
        image_size=args.image_size,
        num_classes=args.num_classes,
        rng=rng,
    )
    _save_split(
        root_dir=args.root_dir,
        split="val",
        count=args.val_count,
        image_size=args.image_size,
        num_classes=args.num_classes,
        rng=rng,
    )
    _save_psiphi(args.root_dir, num_classes=args.num_classes)

    print(f"example dataset created at: {args.root_dir}")


if __name__ == "__main__":
    main()
