from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode, RandomResizedCrop
from torchvision.transforms import functional as TF

from usimgen.config.schema import DataConfig
from usimgen.data.adapters import mask_to_onehot
from usimgen.data.registry import register_dataset
from usimgen.utils.image_channels import resolve_pil_mode


class StandardPairsDataset(Dataset):
    def __init__(self, config: DataConfig, split: str) -> None:
        self.root_dir = Path(config.root_dir)
        self.image_size = config.image_size
        self.image_channels = config.image_channels
        self.image_mode = resolve_pil_mode(config.image_channels)
        self.num_classes = config.num_classes
        self.ignore_index = config.ignore_index
        self.image_suffix = config.image_suffix
        self.mask_suffix = config.mask_suffix
        self.mask_file_extension = config.mask_file_extension
        self.image_extensions = {ext.lower() for ext in config.image_extensions}
        self.is_train = split == "train"
        self.augment_enabled = bool(config.augment_enabled)
        self.augment_hflip_prob = float(config.augment_hflip_prob)
        self.augment_color_jitter = float(config.augment_color_jitter)
        self.augment_random_resized_crop = bool(config.augment_random_resized_crop)
        self.augment_crop_min_scale = float(config.augment_crop_min_scale)
        self.augment_crop_max_scale = float(config.augment_crop_max_scale)

        image_root = self.root_dir / config.image_dirname / split
        mask_root = self.root_dir / config.mask_dirname / split

        if not image_root.exists() or not mask_root.exists():
            raise FileNotFoundError(f"Dataset directory not found: {image_root} or {mask_root}.")

        self.samples: list[tuple[str, Path, Path]] = []
        for image_path in sorted(image_root.rglob("*")):
            if not image_path.is_file() or image_path.suffix.lower() not in self.image_extensions:
                continue

            relative = image_path.relative_to(image_root)
            stem = relative.stem
            if self.image_suffix:
                if not stem.endswith(self.image_suffix):
                    continue
                stem = stem[: -len(self.image_suffix)]

            mask_name = f"{stem}{self.mask_suffix}{self.mask_file_extension}"
            mask_path = mask_root / relative.parent / mask_name
            if mask_path.exists():
                self.samples.append((relative.as_posix(), image_path, mask_path))

        if len(self.samples) == 0:
            raise RuntimeError("No valid image-mask pairs found in standard_pairs dataset.")
        if config.max_samples is not None:
            self.samples = self.samples[: config.max_samples]

    def _apply_train_augmentations(
        self,
        image: Image.Image,
        mask: Image.Image,
    ) -> tuple[Image.Image, Image.Image]:
        if not self.is_train or not self.augment_enabled:
            return image, mask

        if self.augment_random_resized_crop:
            crop_min = min(self.augment_crop_min_scale, self.augment_crop_max_scale)
            crop_max = max(self.augment_crop_min_scale, self.augment_crop_max_scale)
            top, left, height, width = RandomResizedCrop.get_params(
                image,
                scale=(crop_min, crop_max),
                ratio=(1.0, 1.0),
            )
            image = TF.resized_crop(
                image,
                top,
                left,
                height,
                width,
                [self.image_size, self.image_size],
                InterpolationMode.BILINEAR,
            )
            mask = TF.resized_crop(
                mask,
                top,
                left,
                height,
                width,
                [self.image_size, self.image_size],
                InterpolationMode.NEAREST,
            )
        else:
            image = TF.resize(image, [self.image_size, self.image_size], InterpolationMode.BILINEAR)
            mask = TF.resize(mask, [self.image_size, self.image_size], InterpolationMode.NEAREST)

        if self.augment_hflip_prob > 0.0 and torch.rand(1).item() < self.augment_hflip_prob:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        jitter = max(self.augment_color_jitter, 0.0)
        if jitter > 0.0:
            brightness = 1.0 + (torch.rand(1).item() * 2.0 - 1.0) * jitter
            contrast = 1.0 + (torch.rand(1).item() * 2.0 - 1.0) * jitter
            image = TF.adjust_brightness(image, brightness)
            image = TF.adjust_contrast(image, contrast)
            if self.image_channels == 3:
                saturation = 1.0 + (torch.rand(1).item() * 2.0 - 1.0) * jitter
                image = TF.adjust_saturation(image, saturation)

        return image, mask

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sample_id, image_path, mask_path = self.samples[index]
        image = Image.open(image_path).convert(self.image_mode)
        mask = Image.open(mask_path)

        image, mask = self._apply_train_augmentations(image, mask)
        if not (self.is_train and self.augment_enabled and self.augment_random_resized_crop):
            image = TF.resize(image, [self.image_size, self.image_size], InterpolationMode.BILINEAR)
            mask = TF.resize(mask, [self.image_size, self.image_size], InterpolationMode.NEAREST)

        image_tensor = TF.to_tensor(image) * 2.0 - 1.0
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64))
        semantic_map = mask_to_onehot(
            mask_tensor,
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
        )

        return {
            "image": image_tensor,
            "mask_index": mask_tensor,
            "semantic_map": semantic_map,
            "sample_id": sample_id,
            "image_path": str(image_path.resolve()),
            "mask_path": str(mask_path.resolve()),
        }


def _build_standard_pairs_dataset(config: DataConfig, split: str) -> StandardPairsDataset:
    return StandardPairsDataset(config=config, split=split)


register_dataset("standard_pairs", _build_standard_pairs_dataset)
