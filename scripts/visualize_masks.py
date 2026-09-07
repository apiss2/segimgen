from __future__ import annotations

import argparse
import colorsys
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
PALETTE = np.array(
    [
        (0, 0, 0),
        (230, 25, 75),
        (60, 180, 75),
        (255, 225, 25),
        (0, 130, 200),
        (245, 130, 48),
        (145, 30, 180),
        (70, 240, 240),
        (240, 50, 230),
        (210, 245, 60),
        (250, 190, 190),
        (0, 128, 128),
        (230, 190, 255),
        (170, 110, 40),
        (255, 250, 200),
        (128, 0, 0),
        (170, 255, 195),
        (128, 128, 0),
        (255, 215, 180),
        (0, 0, 128),
    ],
    dtype=np.uint8,
)


def _load_mask(mask_path: Path) -> np.ndarray:
    with Image.open(mask_path) as mask_image:
        mask = np.asarray(mask_image)

    if mask.ndim == 3:
        if mask.shape[2] == 1 or np.array_equal(mask, mask[..., :1]):
            mask = mask[..., 0]
        else:
            raise ValueError(f"マスクは単一チャンネルである必要があります: {mask_path}")

    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f"マスクは2次元の整数ID画像である必要があります: {mask_path}")
    if np.any(mask < 0):
        raise ValueError(f"マスクに負のIDがあります: {mask_path}")

    return mask.astype(np.int64, copy=False)


def _class_color(class_id: int) -> tuple[int, int, int]:
    if class_id < len(PALETTE):
        return tuple(int(value) for value in PALETTE[class_id])

    hue = ((class_id - len(PALETTE) + 1) * 0.618033988749895) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.8, 1.0)
    return tuple(round(channel * 255) for channel in (red, green, blue))


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """マスクIDをRGB画像へ変換する。ID 0は黒で固定する。"""
    if mask.size == 0:
        return np.empty((*mask.shape, 3), dtype=np.uint8)

    max_class_id = int(mask.max())
    colors = np.array(
        [_class_color(class_id) for class_id in range(max_class_id + 1)], dtype=np.uint8
    )
    return colors[mask]


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"画像とマスクのサイズが一致しません: image={image.shape[:2]}, mask={mask.shape}"
        )

    colored_mask = colorize_mask(mask)
    foreground = mask != 0
    result = image.copy()
    result[foreground] = (
        image[foreground] * (1.0 - alpha) + colored_mask[foreground] * alpha
    ).astype(np.uint8)
    return result


def _find_image_path(image_dir: Path, relative_mask_path: Path) -> Path:
    image_path = image_dir / relative_mask_path
    if image_path.is_file():
        return image_path

    candidates = sorted(
        path
        for path in image_path.parent.glob(f"{image_path.stem}.*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"対応する画像が見つかりません: {image_path}")
    raise RuntimeError(f"対応する画像が複数あります: {candidates}")


def _visualize_file(
    mask_path: Path,
    output_path: Path,
    image_path: Path | None,
    alpha: float,
) -> None:
    mask = _load_mask(mask_path)
    if image_path is None:
        output = colorize_mask(mask)
    else:
        with Image.open(image_path) as image_file:
            image = np.asarray(image_file.convert("RGB"))
        output = overlay_mask(image, mask, alpha)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output, mode="RGB").save(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="マスクIDを色分けして可視化し、必要に応じて元画像へ重畳します。"
    )
    parser.add_argument("--mask-dir", type=Path, required=True, help="入力マスクフォルダ")
    parser.add_argument("--output-dir", type=Path, required=True, help="可視化画像の保存先")
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="重畳に使う画像フォルダ。マスクと同じ相対パス・ファイル名を想定します",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="重畳時のマスク透明度。0から1まで。既定値は0.5",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.mask_dir.is_dir():
        raise NotADirectoryError(f"マスクフォルダが見つかりません: {args.mask_dir}")
    if args.image_dir is not None and not args.image_dir.is_dir():
        raise NotADirectoryError(f"画像フォルダが見つかりません: {args.image_dir}")
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha は0から1の範囲で指定してください")

    mask_paths = sorted(
        path
        for path in args.mask_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not mask_paths:
        raise FileNotFoundError(f"画像ファイル形式のマスクが見つかりません: {args.mask_dir}")

    for mask_path in mask_paths:
        relative_path = mask_path.relative_to(args.mask_dir)
        image_path = (
            _find_image_path(args.image_dir, relative_path) if args.image_dir is not None else None
        )
        _visualize_file(
            mask_path=mask_path,
            output_path=args.output_dir / relative_path,
            image_path=image_path,
            alpha=args.alpha,
        )

    mode = "重畳" if args.image_dir is not None else "色分け"
    print(f"{len(mask_paths)}枚を{mode}して保存しました: {args.output_dir}")


if __name__ == "__main__":
    main()
