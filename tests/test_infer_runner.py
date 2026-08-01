import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from usimgen.config.schema import (
    DataConfig,
    ExperimentConfig,
    InferConfig,
    SDMMethodConfig,
    TrainConfig,
)
from usimgen.runners import infer as infer_runner


class _DummyAdapter:
    def __init__(self) -> None:
        self.seen_use_ema: list[bool | None] = []
        self.seen_batch_sizes: list[int] = []
        self.loaded_checkpoints: list[tuple[str, bool]] = []

    def load_checkpoint(self, checkpoint_path: str, *, load_training_state: bool = True) -> None:
        self.loaded_checkpoints.append((checkpoint_path, load_training_state))

    def infer(self, batch, use_ema: bool | None = None, *, initial_noise=None):
        del initial_noise
        self.seen_use_ema.append(use_ema)
        batch_size = int(batch["semantic_map"].shape[0])
        self.seen_batch_sizes.append(batch_size)
        return {"generated_image": torch.zeros((batch_size, 3, 4, 4), dtype=torch.float32)}


def _build_config(
    tmp_path: Path,
    *,
    use_ema: bool | None = None,
    seed: int | None = None,
    num_samples: int = 1,
    batch_size: int = 1,
    output_dir: Path | None = None,
    overwrite_output: bool = False,
) -> ExperimentConfig:
    checkpoint_path = tmp_path / "dummy.pt"
    checkpoint_path.touch(exist_ok=True)
    infer_kwargs: dict[str, object] = {
        "checkpoint_path": checkpoint_path,
        "output_dir": output_dir or tmp_path / "infer",
        "overwrite_output": overwrite_output,
        "num_samples": num_samples,
        "batch_size": batch_size,
    }
    if use_ema is not None:
        infer_kwargs["use_ema"] = use_ema
    if seed is not None:
        infer_kwargs["seed"] = seed

    return ExperimentConfig(
        experiment_name="test_infer_runner",
        method=SDMMethodConfig(channel_mult=(1, 1)),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=tmp_path,
            image_size=4,
            num_classes=3,
            batch_size=1,
            num_workers=0,
        ),
        train=TrainConfig(
            output_dir=tmp_path / "out",
            max_steps=1,
            log_every=1,
            save_every=1,
            learning_rate=1e-4,
            preview_enabled=False,
            tensorboard_enabled=False,
        ),
        infer=InferConfig(**infer_kwargs),
    )


def _build_batch(indices: list[int]) -> dict[str, torch.Tensor | list[str]]:
    batch_size = len(indices)
    return {
        "semantic_map": torch.zeros((batch_size, 3, 4, 4), dtype=torch.float32),
        "sample_id": [f"subject_{index:03d}/image.png" for index in indices],
        "image_path": [f"references/subject_{index:03d}/image.png" for index in indices],
        "mask_path": [f"masks/subject_{index:03d}/image.png" for index in indices],
    }


def _load_manifest(output_dir: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in (output_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]


@pytest.mark.parametrize(
    ("use_ema", "expected"),
    [
        (None, True),
        (False, False),
    ],
)
def test_run_infer_passes_configured_use_ema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_ema: bool | None,
    expected: bool,
) -> None:
    adapter = _DummyAdapter()
    batch = _build_batch([0])

    monkeypatch.setattr(infer_runner, "build_dataloader", lambda *args, **kwargs: [batch])
    monkeypatch.setattr(infer_runner, "build_method_adapter", lambda *args, **kwargs: adapter)

    config = _build_config(tmp_path, use_ema=use_ema)

    generated = infer_runner.run_infer(config)

    assert generated == 1
    assert adapter.seen_use_ema == [expected]
    assert adapter.loaded_checkpoints == [(str(config.infer.checkpoint_path.resolve()), False)]


def test_run_infer_applies_seed_before_building_dataloader_and_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _DummyAdapter()
    batch = _build_batch([0])
    dataloader_seeds: list[int | None] = []
    build_random_values: list[tuple[float, float, float]] = []

    def _build_dataloader(*args, **kwargs):
        del args
        dataloader_seeds.append(kwargs["seed"])
        return [batch]

    def _build_adapter(*args, **kwargs):
        del args, kwargs
        build_random_values.append(
            (random.random(), float(np.random.random()), float(torch.rand(1).item()))
        )
        return adapter

    monkeypatch.setattr(infer_runner, "build_dataloader", _build_dataloader)
    monkeypatch.setattr(infer_runner, "build_method_adapter", _build_adapter)

    config = _build_config(tmp_path, seed=123, overwrite_output=True)

    infer_runner.run_infer(config)
    infer_runner.run_infer(config)

    assert dataloader_seeds == [123, 123]
    assert build_random_values[0] == build_random_values[1]


def test_run_infer_slices_last_batch_to_requested_sample_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _DummyAdapter()
    batches = [_build_batch([0, 1, 2]), _build_batch([3, 4, 5])]
    monkeypatch.setattr(infer_runner, "build_dataloader", lambda *args, **kwargs: batches)
    monkeypatch.setattr(infer_runner, "build_method_adapter", lambda *args, **kwargs: adapter)
    config = _build_config(tmp_path, num_samples=5, batch_size=3)

    generated = infer_runner.run_infer(config)

    manifest = _load_manifest(config.infer.output_dir)
    generated_paths = [
        config.infer.output_dir / str(record["generated_path"]) for record in manifest
    ]
    assert generated == 5
    assert adapter.seen_batch_sizes == [3, 2]
    assert len(manifest) == 5
    assert all(path.is_file() for path in generated_paths)
    assert len(list((config.infer.output_dir / "images").rglob("*.png"))) == 5


def test_run_infer_rejects_missing_checkpoint_before_data_or_model_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _build_config(tmp_path)
    config.infer.checkpoint_path.unlink()

    def _unexpected_call(*args, **kwargs):
        del args, kwargs
        raise AssertionError("チェックポイント検証前にデータまたはモデルを構築しました")

    monkeypatch.setattr(infer_runner, "build_dataloader", _unexpected_call)
    monkeypatch.setattr(infer_runner, "build_method_adapter", _unexpected_call)

    with pytest.raises(FileNotFoundError, match="推論チェックポイントが見つかりません"):
        infer_runner.run_infer(config)

    assert not config.infer.output_dir.exists()


def test_run_infer_rejects_nonempty_output_without_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _build_config(tmp_path)
    config.infer.output_dir.mkdir(parents=True)
    stale_path = config.infer.output_dir / "stale.png"
    stale_path.write_bytes(b"stale")

    def _unexpected_call(*args, **kwargs):
        del args, kwargs
        raise AssertionError("出力先検証前にデータまたはモデルを構築しました")

    monkeypatch.setattr(infer_runner, "build_dataloader", _unexpected_call)
    monkeypatch.setattr(infer_runner, "build_method_adapter", _unexpected_call)

    with pytest.raises(FileExistsError, match="推論出力先が空ではありません"):
        infer_runner.run_infer(config)

    assert stale_path.read_bytes() == b"stale"


def test_run_infer_recreates_nonempty_output_when_overwrite_is_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _DummyAdapter()
    config = _build_config(tmp_path, overwrite_output=True)
    config.infer.output_dir.mkdir(parents=True)
    stale_path = config.infer.output_dir / "stale.png"
    stale_path.write_bytes(b"stale")
    monkeypatch.setattr(
        infer_runner,
        "build_dataloader",
        lambda *args, **kwargs: [_build_batch([0])],
    )
    monkeypatch.setattr(infer_runner, "build_method_adapter", lambda *args, **kwargs: adapter)

    generated = infer_runner.run_infer(config)

    assert generated == 1
    assert not stale_path.exists()
    assert (config.infer.output_dir / "manifest.jsonl").is_file()


def test_run_infer_rejects_overwrite_that_would_delete_checkpoint(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "infer"
    config = _build_config(
        tmp_path,
        output_dir=output_dir,
        overwrite_output=True,
    )
    checkpoint_path = output_dir / "latest.pt"
    output_dir.mkdir(parents=True)
    checkpoint_path.write_bytes(b"checkpoint")
    config.infer.checkpoint_path = checkpoint_path

    with pytest.raises(ValueError, match="保護対象を包含"):
        infer_runner.run_infer(config)

    assert checkpoint_path.read_bytes() == b"checkpoint"


def test_run_infer_keeps_sample_mapping_across_batch_sizes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    indices = list(range(5))

    def _build_dataloader(*args, **kwargs):
        del args
        batch_size = kwargs["batch_size_override"]
        return [
            _build_batch(indices[offset : offset + batch_size])
            for offset in range(0, len(indices), batch_size)
        ]

    monkeypatch.setattr(infer_runner, "build_dataloader", _build_dataloader)
    monkeypatch.setattr(
        infer_runner,
        "build_method_adapter",
        lambda *args, **kwargs: _DummyAdapter(),
    )
    config_small = _build_config(
        tmp_path,
        num_samples=5,
        batch_size=2,
        output_dir=tmp_path / "infer_small",
    )
    config_large = _build_config(
        tmp_path,
        num_samples=5,
        batch_size=4,
        output_dir=tmp_path / "infer_large",
    )

    infer_runner.run_infer(config_small)
    infer_runner.run_infer(config_large)

    def _sample_mapping(output_dir: Path) -> dict[str, str]:
        return {
            str(record["sample_id"]): str(record["generated_path"])
            for record in _load_manifest(output_dir)
        }

    assert _sample_mapping(config_small.infer.output_dir) == _sample_mapping(
        config_large.infer.output_dir
    )


def test_run_infer_rejects_insufficient_dataset_without_publishing_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _DummyAdapter()
    monkeypatch.setattr(
        infer_runner,
        "build_dataloader",
        lambda *args, **kwargs: [_build_batch([0, 1, 2])],
    )
    monkeypatch.setattr(infer_runner, "build_method_adapter", lambda *args, **kwargs: adapter)
    config = _build_config(tmp_path, num_samples=5, batch_size=3)

    with pytest.raises(ValueError, match="標本数がinfer.num_samplesより少ない"):
        infer_runner.run_infer(config)

    assert adapter.seen_batch_sizes == [3]
    assert not (config.infer.output_dir / "manifest.jsonl").exists()
    assert not (config.infer.output_dir / ".manifest.jsonl.tmp").exists()


def test_run_infer_rejects_fp16_on_cpu_before_output_or_model_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _build_config(tmp_path)
    config.train.mixed_precision = "fp16"
    monkeypatch.setattr(
        infer_runner,
        "resolve_execution_device",
        lambda: torch.device("cpu"),
    )

    def _unexpected_call(*args, **kwargs):
        del args, kwargs
        raise AssertionError("精度検証前にデータまたはアダプターを構築しました")

    monkeypatch.setattr(infer_runner, "build_dataloader", _unexpected_call)
    monkeypatch.setattr(infer_runner, "build_method_adapter", _unexpected_call)

    with pytest.raises(ValueError, match="CUDA"):
        infer_runner.run_infer(config)

    assert not config.infer.output_dir.exists()
