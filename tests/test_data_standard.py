from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from usimgen.config.schema import DataConfig, ExperimentConfig, SDMMethodConfig, TrainConfig
from usimgen.data.adapters import mask_to_onehot
from usimgen.data.builder import build_dataloader
from usimgen.data.cityscapes import CityscapesMaskDataset
from usimgen.data.standard_pairs import StandardPairsDataset


def _create_dataset_tree(root_dir: Path) -> None:
    for split in ["train", "val"]:
        (root_dir / "images" / split / "scene").mkdir(parents=True, exist_ok=True)
        (root_dir / "masks" / split / "scene").mkdir(parents=True, exist_ok=True)

        image = (np.random.rand(16, 16, 3) * 255).astype(np.uint8)
        mask = np.random.randint(0, 19, size=(16, 16), dtype=np.uint8)
        mask[0, 0] = 255
        name = "sample"

        Image.fromarray(image).save(root_dir / "images" / split / "scene" / f"{name}.png")
        Image.fromarray(mask).save(root_dir / "masks" / split / "scene" / f"{name}.png")


def test_standard_pairs_dataset_output_contract(tmp_path: Path) -> None:
    _create_dataset_tree(tmp_path)

    config = DataConfig(
        dataset="standard_pairs",
        root_dir=tmp_path,
        image_size=16,
        num_classes=19,
        ignore_index=255,
    )
    dataset = StandardPairsDataset(config=config, split="train")
    sample = dataset[0]

    assert sample["image"].shape == (3, 16, 16)
    assert sample["image"].dtype == torch.float32
    assert sample["image"].min() >= -1.0
    assert sample["image"].max() <= 1.0

    assert sample["mask_index"].shape == (16, 16)
    assert sample["mask_index"].dtype == torch.int64

    assert sample["semantic_map"].shape == (19, 16, 16)
    assert sample["semantic_map"].dtype == torch.float32
    assert torch.all(sample["semantic_map"][:, 0, 0] == 0.0)
    assert sample["sample_id"] == "scene/sample.png"
    assert sample["image_path"] == str(
        (tmp_path / "images" / "train" / "scene" / "sample.png").resolve()
    )
    assert sample["mask_path"] == str(
        (tmp_path / "masks" / "train" / "scene" / "sample.png").resolve()
    )


def test_cityscapes_dataset_returns_city_sample_id_and_resolved_paths(tmp_path: Path) -> None:
    city = "berlin"
    sample_name = "berlin_000000_000001"
    image_path = tmp_path / "leftImg8bit" / "val" / city / f"{sample_name}_leftImg8bit.png"
    mask_path = tmp_path / "gtFine" / "val" / city / f"{sample_name}_gtFine_labelTrainIds.png"
    image_path.parent.mkdir(parents=True)
    mask_path.parent.mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_path)
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(mask_path)

    dataset = CityscapesMaskDataset(
        root_dir=tmp_path,
        split="val",
        image_size=8,
        image_channels=3,
        num_classes=19,
        ignore_index=255,
    )

    sample = dataset[0]

    assert sample["sample_id"] == f"{city}/{sample_name}_leftImg8bit.png"
    assert sample["image_path"] == str(image_path.resolve())
    assert sample["mask_path"] == str(mask_path.resolve())


def test_standard_pairs_dataset_supports_grayscale_images(tmp_path: Path) -> None:
    _create_dataset_tree(tmp_path)

    config = DataConfig(
        dataset="standard_pairs",
        root_dir=tmp_path,
        image_size=16,
        image_channels=1,
        num_classes=19,
        ignore_index=255,
        augment_enabled=True,
        augment_color_jitter=0.2,
    )
    dataset = StandardPairsDataset(config=config, split="train")
    sample = dataset[0]

    assert sample["image"].shape == (1, 16, 16)
    assert sample["image"].dtype == torch.float32
    assert sample["image"].min() >= -1.0
    assert sample["image"].max() <= 1.0


def test_mask_to_onehot_raises_on_out_of_range_without_ignore() -> None:
    mask = torch.tensor([[0, 1], [2, 99]], dtype=torch.int64)
    with pytest.raises(ValueError):
        mask_to_onehot(mask, num_classes=3, ignore_index=None)


def test_standard_pairs_train_augmentation_hflip(tmp_path: Path) -> None:
    _create_dataset_tree(tmp_path)

    no_aug_config = DataConfig(
        dataset="standard_pairs",
        root_dir=tmp_path,
        image_size=16,
        num_classes=19,
        ignore_index=255,
        augment_enabled=False,
    )
    hflip_config = DataConfig(
        dataset="standard_pairs",
        root_dir=tmp_path,
        image_size=16,
        num_classes=19,
        ignore_index=255,
        augment_enabled=True,
        augment_hflip_prob=1.0,
    )

    plain = StandardPairsDataset(config=no_aug_config, split="train")[0]["mask_index"]
    flipped = StandardPairsDataset(config=hflip_config, split="train")[0]["mask_index"]

    assert torch.equal(flipped, torch.flip(plain, dims=[1]))


def test_standard_pairs_val_split_skips_train_augmentations(tmp_path: Path) -> None:
    _create_dataset_tree(tmp_path)

    no_aug_config = DataConfig(
        dataset="standard_pairs",
        root_dir=tmp_path,
        image_size=16,
        num_classes=19,
        ignore_index=255,
        augment_enabled=False,
    )
    aug_config = DataConfig(
        dataset="standard_pairs",
        root_dir=tmp_path,
        image_size=16,
        num_classes=19,
        ignore_index=255,
        augment_enabled=True,
        augment_hflip_prob=1.0,
        augment_color_jitter=0.5,
        augment_random_resized_crop=True,
        augment_crop_min_scale=0.5,
        augment_crop_max_scale=0.9,
    )

    plain = StandardPairsDataset(config=no_aug_config, split="val")[0]
    augmented = StandardPairsDataset(config=aug_config, split="val")[0]

    assert torch.equal(augmented["mask_index"], plain["mask_index"])
    assert torch.equal(augmented["semantic_map"], plain["semantic_map"])
    assert torch.equal(augmented["image"], plain["image"])


def test_build_dataloader_sets_seeded_generator(tmp_path: Path) -> None:
    _create_dataset_tree(tmp_path)

    config = ExperimentConfig(
        experiment_name="test_loader_seed",
        method=SDMMethodConfig(channel_mult=(1, 1)),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=tmp_path,
            image_size=16,
            num_classes=19,
            ignore_index=255,
            batch_size=1,
            num_workers=0,
        ),
        train=TrainConfig(max_steps=1),
    )

    dataloader = build_dataloader(config, split="train", seed=123)
    assert dataloader.generator is not None
    assert dataloader.worker_init_fn is not None
