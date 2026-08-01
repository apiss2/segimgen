import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from usimgen.config.schema import (
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    InferConfig,
    SDMMethodConfig,
    TrainConfig,
)
from usimgen.eval import paired_metrics as paired_metrics_module
from usimgen.eval import runner as runner_module
from usimgen.eval.fid import compute_fid
from usimgen.eval.runner import run_all_metrics, save_metrics

_ManifestEntry = tuple[str, str, str, int, int]


def _solid_image(value: int, *, image_channels: int, image_size: int = 16) -> np.ndarray:
    if image_channels == 1:
        return np.full((image_size, image_size), value, dtype=np.uint8)
    return np.full((image_size, image_size, image_channels), value, dtype=np.uint8)


def _write_manifest_outputs(
    root_dir: Path,
    *,
    image_channels: int = 3,
    entries: list[_ManifestEntry] | None = None,
) -> tuple[Path, Path, list[dict[str, object]]]:
    output_dir = root_dir / "infer"
    reference_dir = root_dir / "references"
    mask_dir = root_dir / "masks"
    output_dir.mkdir(parents=True)
    reference_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    if entries is None:
        entries = [
            ("scene/sample_0000.png", "images/scene/sample_0000.png", "sample_0000.png", 45, 40),
            ("scene/sample_0001.png", "images/scene/sample_0001.png", "sample_0001.png", 65, 60),
        ]

    checkpoint_path = (root_dir / "latest.pt").resolve()
    checkpoint_path.write_bytes(b"checkpoint")
    records: list[dict[str, object]] = []
    for index, (
        sample_id,
        generated_relative_path,
        reference_name,
        generated_value,
        reference_value,
    ) in enumerate(entries):
        generated_path = output_dir / generated_relative_path
        reference_path = reference_dir / reference_name
        mask_path = mask_dir / f"mask_{index:04d}.png"
        generated_path.parent.mkdir(parents=True, exist_ok=True)
        reference_path.parent.mkdir(parents=True, exist_ok=True)

        Image.fromarray(_solid_image(generated_value, image_channels=image_channels)).save(
            generated_path
        )
        Image.fromarray(_solid_image(reference_value, image_channels=image_channels)).save(
            reference_path
        )
        Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(mask_path)

        records.append(
            {
                "sample_id": sample_id,
                "generated_path": generated_relative_path,
                "reference_path": str(reference_path.resolve()),
                "mask_path": str(mask_path.resolve()),
                "seed": 42,
                "checkpoint_path": str(checkpoint_path),
                "method": "sdm",
                "sampler": "ddim",
                "num_inference_steps": 50,
            }
        )

    manifest_path = output_dir / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return output_dir, checkpoint_path, records


def _build_config(
    root_dir: Path,
    output_dir: Path,
    checkpoint_path: Path,
    *,
    image_channels: int = 3,
    num_samples: int = 2,
    metrics: list[str] | None = None,
    eval_batch_size: int = 8,
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test_eval_metrics",
        method=SDMMethodConfig(channel_mult=(1, 1)),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=root_dir / "dataset_not_used_for_evaluation",
            image_size=16,
            image_channels=image_channels,
            num_classes=4,
            ignore_index=255,
            batch_size=2,
            num_workers=0,
        ),
        train=TrainConfig(),
        infer=InferConfig(
            checkpoint_path=checkpoint_path,
            output_dir=output_dir,
            split="val",
            num_samples=num_samples,
            sampler="ddim",
        ),
        eval=EvalConfig(
            metrics=[] if metrics is None else metrics,
            batch_size=eval_batch_size,
            output_dir=root_dir / "eval",
            show_progress=False,
        ),
    )


def _replace_heavy_fid(monkeypatch, *, result: float = 1.5) -> None:
    monkeypatch.setattr(
        paired_metrics_module,
        "compute_fid_activations",
        lambda images, **kwargs: np.zeros((images.shape[0], 2), dtype=np.float32),
    )
    monkeypatch.setattr(
        paired_metrics_module,
        "compute_fid_from_activations",
        lambda *args: result,
    )


def test_eval_metrics_run_on_manifest_outputs(tmp_path: Path, monkeypatch) -> None:
    output_dir, checkpoint_path, _ = _write_manifest_outputs(tmp_path)
    _replace_heavy_fid(monkeypatch)
    monkeypatch.setattr(paired_metrics_module, "compute_lpips", lambda *args: 0.25)
    config = _build_config(
        tmp_path,
        output_dir,
        checkpoint_path,
        metrics=["fid", "lpips"],
    )

    results = run_all_metrics(config)

    assert results == {
        "num_samples": 2,
        "manifest_num_samples": 2,
        "checkpoint_path": str(checkpoint_path),
        "method": "sdm",
        "fid": 1.5,
        "lpips": 0.25,
    }

    metrics_json_path, metrics_csv_path = save_metrics(results, config.eval.output_dir)
    assert json.loads(metrics_json_path.read_text(encoding="utf-8")) == results
    assert metrics_csv_path.exists()


def test_compute_fid_is_non_negative_for_small_image_shift() -> None:
    real_images = torch.zeros((4, 3, 32, 32), dtype=torch.float32)
    generated_images = real_images.clone()
    generated_images[:, 0, :, :] = 8.0 / 255.0

    fid = compute_fid(real_images, generated_images)

    assert fid >= 0.0


def test_eval_metrics_run_on_grayscale_manifest_outputs(tmp_path: Path, monkeypatch) -> None:
    output_dir, checkpoint_path, _ = _write_manifest_outputs(tmp_path, image_channels=1)
    _replace_heavy_fid(monkeypatch)
    monkeypatch.setattr(paired_metrics_module, "compute_lpips", lambda *args: 0.25)
    config = _build_config(
        tmp_path,
        output_dir,
        checkpoint_path,
        image_channels=1,
        metrics=["fid", "lpips"],
    )

    results = run_all_metrics(config)

    assert results["fid"] == 1.5
    assert results["lpips"] == 0.25


def test_compute_fid_supports_grayscale_tensors() -> None:
    real_images = torch.zeros((4, 1, 32, 32), dtype=torch.float32)
    generated_images = real_images.clone()
    generated_images[:, 0, :, :] = 8.0 / 255.0

    fid = compute_fid(real_images, generated_images)

    assert fid >= 0.0


def test_eval_metrics_support_clip_similarity(tmp_path: Path, monkeypatch) -> None:
    output_dir, checkpoint_path, _ = _write_manifest_outputs(tmp_path)
    monkeypatch.setattr(
        paired_metrics_module,
        "compute_clip_similarity",
        lambda *args, **kwargs: 0.75,
    )
    config = _build_config(
        tmp_path,
        output_dir,
        checkpoint_path,
        metrics=["clip_similarity"],
    )

    results = run_all_metrics(config)

    assert results["clip_similarity"] == 0.75


def test_eval_metrics_pairs_images_in_manifest_order(tmp_path: Path, monkeypatch) -> None:
    entries = [
        ("scene/z.png", "images/z.png", "a.png", 10, 11),
        ("scene/a.png", "images/a.png", "z.png", 200, 201),
    ]
    output_dir, checkpoint_path, _ = _write_manifest_outputs(tmp_path, entries=entries)
    observed_pairs: list[tuple[int, int]] = []

    class _RecordingAccumulator:
        def __init__(self, **kwargs) -> None:
            del kwargs

        def update(
            self,
            *,
            real_batch: torch.Tensor,
            generated_batch: torch.Tensor,
        ) -> None:
            for real, generated in zip(real_batch, generated_batch, strict=True):
                observed_pairs.append(
                    (
                        round(float(generated.mean()) * 255),
                        round(float(real.mean()) * 255),
                    )
                )

        def finalize(self) -> dict[str, float]:
            return {}

    monkeypatch.setattr(runner_module, "PairedMetricAccumulator", _RecordingAccumulator)
    config = _build_config(
        tmp_path,
        output_dir,
        checkpoint_path,
        eval_batch_size=1,
    )

    run_all_metrics(config)

    assert observed_pairs == [(10, 11), (200, 201)]


def test_eval_metrics_ignore_png_not_listed_in_manifest(tmp_path: Path) -> None:
    output_dir, checkpoint_path, _ = _write_manifest_outputs(tmp_path)
    Image.fromarray(np.zeros((8, 8, 4), dtype=np.uint8)).save(output_dir / "stale.png")
    config = _build_config(tmp_path, output_dir, checkpoint_path)

    results = run_all_metrics(config)

    assert results["manifest_num_samples"] == 2


def test_eval_metrics_reject_duplicate_sample_id(tmp_path: Path) -> None:
    entries = [
        ("scene/duplicate.png", "images/first.png", "first.png", 10, 11),
        ("scene/duplicate.png", "images/second.png", "second.png", 20, 21),
    ]
    output_dir, checkpoint_path, _ = _write_manifest_outputs(tmp_path, entries=entries)
    config = _build_config(tmp_path, output_dir, checkpoint_path)

    with pytest.raises(ValueError, match="sample_id.*重複"):
        run_all_metrics(config)


def test_eval_metrics_reject_duplicate_generated_path(tmp_path: Path) -> None:
    entries = [
        ("scene/first.png", "images/shared.png", "first.png", 10, 11),
        ("scene/second.png", "images/shared.png", "second.png", 20, 21),
    ]
    output_dir, checkpoint_path, _ = _write_manifest_outputs(tmp_path, entries=entries)
    config = _build_config(tmp_path, output_dir, checkpoint_path)

    with pytest.raises(ValueError, match="generated_path.*重複"):
        run_all_metrics(config)


@pytest.mark.parametrize("missing_key", ["generated_path", "reference_path", "mask_path"])
def test_eval_metrics_reject_missing_manifest_file(
    tmp_path: Path,
    missing_key: str,
) -> None:
    output_dir, checkpoint_path, records = _write_manifest_outputs(tmp_path)
    missing_value = records[0][missing_key]
    assert isinstance(missing_value, str)
    missing_path = (
        output_dir / missing_value if missing_key == "generated_path" else Path(missing_value)
    )
    missing_path.unlink()
    config = _build_config(tmp_path, output_dir, checkpoint_path)

    with pytest.raises(FileNotFoundError, match=missing_key):
        run_all_metrics(config)


def test_eval_metrics_reject_manifest_count_mismatch(tmp_path: Path) -> None:
    output_dir, checkpoint_path, _ = _write_manifest_outputs(tmp_path)
    config = _build_config(
        tmp_path,
        output_dir,
        checkpoint_path,
        num_samples=3,
    )

    with pytest.raises(ValueError, match="manifestの件数とinfer.num_samples"):
        run_all_metrics(config)


def test_eval_metrics_reject_image_channel_mismatch(tmp_path: Path) -> None:
    output_dir, checkpoint_path, records = _write_manifest_outputs(tmp_path)
    reference_path = records[0]["reference_path"]
    assert isinstance(reference_path, str)
    Image.fromarray(_solid_image(40, image_channels=1)).save(reference_path)
    config = _build_config(tmp_path, output_dir, checkpoint_path)

    with pytest.raises(ValueError, match="チャンネル数"):
        run_all_metrics(config)
