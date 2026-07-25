from pathlib import Path

import numpy as np
import torch
from PIL import Image

from usimgen.config.schema import (
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    InferConfig,
    MethodConfig,
    TrainConfig,
)
from usimgen.eval import paired_metrics as paired_metrics_module
from usimgen.eval.fid import compute_fid
from usimgen.eval.runner import run_all_metrics, save_metrics


def _create_minimal_dataset(root_dir: Path, *, image_channels: int = 3) -> None:
    (root_dir / "images" / "val" / "scene").mkdir(parents=True, exist_ok=True)
    (root_dir / "masks" / "val" / "scene").mkdir(parents=True, exist_ok=True)

    for index in range(2):
        if image_channels == 1:
            image = np.zeros((16, 16), dtype=np.uint8)
            image[...] = 40 + index * 20
        else:
            image = np.zeros((16, 16, 3), dtype=np.uint8)
            image[..., 0] = 40 + index * 20
            image[..., 1] = 60 + index * 15
            image[..., 2] = 80 + index * 10

        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[:8, :] = 1
        mask[8:, :] = 2

        name = f"sample_{index:04d}"
        Image.fromarray(image).save(root_dir / "images" / "val" / "scene" / f"{name}.png")
        Image.fromarray(mask).save(root_dir / "masks" / "val" / "scene" / f"{name}.png")


def _create_generated_outputs(output_dir: Path, *, image_channels: int = 3) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(2):
        if image_channels == 1:
            image = np.zeros((16, 16), dtype=np.uint8)
            image[...] = 45 + index * 20
        else:
            image = np.zeros((16, 16, 3), dtype=np.uint8)
            image[..., 0] = 45 + index * 20
            image[..., 1] = 55 + index * 15
            image[..., 2] = 85 + index * 10
        Image.fromarray(image).save(output_dir / f"sample_{index:04d}.png")


def test_eval_metrics_run_on_example_outputs(tmp_path: Path, monkeypatch) -> None:
    dataset_root = tmp_path / "dataset"
    infer_output_dir = tmp_path / "infer"
    eval_output_dir = tmp_path / "eval"

    _create_minimal_dataset(dataset_root)
    _create_generated_outputs(infer_output_dir)
    monkeypatch.setattr(paired_metrics_module, "compute_lpips", lambda *args: 0.25)

    config = ExperimentConfig(
        experiment_name="test_eval_metrics",
        method=MethodConfig(name="sdm", params={}),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=dataset_root,
            image_size=16,
            num_classes=4,
            ignore_index=255,
            batch_size=2,
            num_workers=0,
        ),
        train=TrainConfig(),
        infer=InferConfig(
            checkpoint_path=tmp_path / "dummy.pt",
            output_dir=infer_output_dir,
            split="val",
            num_samples=2,
        ),
        eval=EvalConfig(metrics=["fid", "lpips"], output_dir=eval_output_dir),
    )
    results = run_all_metrics(config)

    assert "fid" in results
    assert "lpips" in results

    metrics_json_path, metrics_csv_path = save_metrics(results, eval_output_dir)
    assert metrics_json_path.exists()
    assert metrics_csv_path.exists()


def test_compute_fid_is_non_negative_for_small_image_shift() -> None:
    real_images = torch.zeros((4, 3, 32, 32), dtype=torch.float32)
    generated_images = real_images.clone()
    generated_images[:, 0, :, :] = 8.0 / 255.0

    fid = compute_fid(real_images, generated_images)

    assert fid >= 0.0


def test_eval_metrics_run_on_grayscale_outputs(tmp_path: Path, monkeypatch) -> None:
    dataset_root = tmp_path / "dataset_gray"
    infer_output_dir = tmp_path / "infer_gray"
    eval_output_dir = tmp_path / "eval_gray"

    _create_minimal_dataset(dataset_root, image_channels=1)
    _create_generated_outputs(infer_output_dir, image_channels=1)
    monkeypatch.setattr(paired_metrics_module, "compute_lpips", lambda *args: 0.25)

    config = ExperimentConfig(
        experiment_name="test_eval_metrics_gray",
        method=MethodConfig(name="sdm", params={}),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=dataset_root,
            image_size=16,
            image_channels=1,
            num_classes=4,
            ignore_index=255,
            batch_size=2,
            num_workers=0,
        ),
        train=TrainConfig(),
        infer=InferConfig(
            checkpoint_path=tmp_path / "dummy.pt",
            output_dir=infer_output_dir,
            split="val",
            num_samples=2,
        ),
        eval=EvalConfig(metrics=["fid", "lpips"], output_dir=eval_output_dir),
    )

    results = run_all_metrics(config)

    assert "fid" in results
    assert "lpips" in results


def test_compute_fid_supports_grayscale_tensors() -> None:
    real_images = torch.zeros((4, 1, 32, 32), dtype=torch.float32)
    generated_images = real_images.clone()
    generated_images[:, 0, :, :] = 8.0 / 255.0

    fid = compute_fid(real_images, generated_images)

    assert fid >= 0.0


def test_eval_metrics_support_clip_similarity(tmp_path: Path, monkeypatch) -> None:
    dataset_root = tmp_path / "dataset_clip"
    infer_output_dir = tmp_path / "infer_clip"

    _create_minimal_dataset(dataset_root)
    _create_generated_outputs(infer_output_dir)

    monkeypatch.setattr(
        paired_metrics_module,
        "compute_clip_similarity",
        lambda *args, **kwargs: 0.75,
    )

    config = ExperimentConfig(
        experiment_name="test_eval_metrics_clip",
        method=MethodConfig(name="sdm", params={}),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=dataset_root,
            image_size=16,
            num_classes=4,
            ignore_index=255,
            batch_size=2,
            num_workers=0,
        ),
        train=TrainConfig(),
        infer=InferConfig(
            checkpoint_path=tmp_path / "dummy.pt",
            output_dir=infer_output_dir,
            split="val",
            num_samples=2,
        ),
        eval=EvalConfig(metrics=["clip_similarity"]),
    )

    results = run_all_metrics(config)

    assert results["clip_similarity"] == 0.75
