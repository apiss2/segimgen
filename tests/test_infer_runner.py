import random
from pathlib import Path

import numpy as np
import pytest
import torch

from usimgen.config.schema import (
    DataConfig,
    ExperimentConfig,
    InferConfig,
    MethodConfig,
    TrainConfig,
)
from usimgen.runners import infer as infer_runner


class _DummyAdapter:
    def __init__(self) -> None:
        self.seen_use_ema: list[bool | None] = []

    def load_checkpoint(self, checkpoint_path: str, *, load_training_state: bool = True) -> None:
        del checkpoint_path, load_training_state

    def infer(self, batch, use_ema: bool | None = None, *, initial_noise=None):
        del initial_noise
        self.seen_use_ema.append(use_ema)
        batch_size = next(iter(batch.values())).shape[0]
        return {"generated_image": torch.zeros((batch_size, 3, 4, 4), dtype=torch.float32)}


def _build_config(
    tmp_path: Path,
    *,
    use_ema: bool | None = None,
    seed: int | None = None,
) -> ExperimentConfig:
    infer_kwargs: dict[str, object] = {
        "checkpoint_path": tmp_path / "dummy.pt",
        "output_dir": tmp_path / "infer",
        "num_samples": 1,
        "batch_size": 1,
    }
    if use_ema is not None:
        infer_kwargs["use_ema"] = use_ema
    if seed is not None:
        infer_kwargs["seed"] = seed

    return ExperimentConfig(
        experiment_name="test_infer_runner",
        method=MethodConfig(name="sdm", params={}),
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
    batch = {"semantic_map": torch.zeros((1, 3, 4, 4), dtype=torch.float32)}

    monkeypatch.setattr(infer_runner, "build_dataloader", lambda *args, **kwargs: [batch])
    monkeypatch.setattr(infer_runner, "build_method_adapter", lambda *args, **kwargs: adapter)
    monkeypatch.setattr(
        infer_runner,
        "_save_generated_images",
        lambda generated_image, output_dir, offset: generated_image.shape[0],
    )

    config = _build_config(tmp_path, use_ema=use_ema)

    generated = infer_runner.run_infer(config)

    assert generated == 1
    assert adapter.seen_use_ema == [expected]


def test_run_infer_applies_seed_before_building_dataloader_and_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _DummyAdapter()
    batch = {"semantic_map": torch.zeros((1, 3, 4, 4), dtype=torch.float32)}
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
    monkeypatch.setattr(
        infer_runner,
        "_save_generated_images",
        lambda generated_image, output_dir, offset: generated_image.shape[0],
    )

    config = _build_config(tmp_path, seed=123)

    infer_runner.run_infer(config)
    infer_runner.run_infer(config)

    assert dataloader_seeds == [123, 123]
    assert build_random_values[0] == build_random_values[1]
