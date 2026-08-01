from pathlib import Path

import torch

from usimgen.config.schema import DataConfig, ExperimentConfig, SDMMethodConfig, TrainConfig
from usimgen.utils import preview_generator as preview_generator_module


class _DummyAdapter:
    def __init__(self) -> None:
        self.ema_use_for_infer = True
        self.seen_ema_flags: list[bool] = []

    def infer(self, batch, use_ema: bool | None = None):
        del batch
        if use_ema is None:
            self.seen_ema_flags.append(self.ema_use_for_infer)
        else:
            self.seen_ema_flags.append(use_ema)
        return {"generated_image": torch.zeros((1, 3, 4, 4), dtype=torch.float32)}


class _SeedCaptureAdapter:
    def __init__(self) -> None:
        self.random_values: list[float] = []

    def infer(self, batch, use_ema: bool | None = None):
        del batch, use_ema
        self.random_values.append(float(torch.rand(1).item()))
        return {"generated_image": torch.zeros((1, 3, 4, 4), dtype=torch.float32)}


def _build_config(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test_preview_generator",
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
            preview_enabled=True,
            preview_use_ema=False,
            preview_num_samples=1,
        ),
    )


def test_preview_generator_overrides_ema_only_during_preview(tmp_path: Path, monkeypatch) -> None:
    batch = {
        "semantic_map": torch.zeros((1, 3, 4, 4), dtype=torch.float32),
        "mask_index": torch.zeros((1, 4, 4), dtype=torch.int64),
        "image": torch.zeros((1, 3, 4, 4), dtype=torch.float32),
    }

    monkeypatch.setattr(
        preview_generator_module,
        "build_dataloader",
        lambda *args, **kwargs: [batch],
    )
    monkeypatch.setattr(
        preview_generator_module,
        "compose_preview_panels",
        lambda **kwargs: [torch.zeros((3, 8, 8), dtype=torch.uint8)],
    )
    monkeypatch.setattr(
        preview_generator_module,
        "save_preview_panels",
        lambda **kwargs: None,
    )

    config = _build_config(tmp_path)
    preview_generator = preview_generator_module.TrainPreviewGenerator(
        config=config,
        output_dir=tmp_path / "out",
    )
    adapter = _DummyAdapter()

    preview_generator.generate(adapter=adapter, step=1)

    assert adapter.seen_ema_flags == [False]
    assert adapter.ema_use_for_infer is True


def test_preview_generator_uses_fixed_preview_seed(tmp_path: Path, monkeypatch) -> None:
    batch = {
        "semantic_map": torch.zeros((1, 3, 4, 4), dtype=torch.float32),
        "mask_index": torch.zeros((1, 4, 4), dtype=torch.int64),
        "image": torch.zeros((1, 3, 4, 4), dtype=torch.float32),
    }

    monkeypatch.setattr(
        preview_generator_module, "build_dataloader", lambda *args, **kwargs: [batch]
    )
    monkeypatch.setattr(
        preview_generator_module,
        "compose_preview_panels",
        lambda **kwargs: [torch.zeros((3, 8, 8), dtype=torch.uint8)],
    )
    monkeypatch.setattr(preview_generator_module, "save_preview_panels", lambda **kwargs: None)

    config = _build_config(tmp_path)
    config.train.preview_seed = 777
    preview_generator = preview_generator_module.TrainPreviewGenerator(
        config=config,
        output_dir=tmp_path / "out",
    )
    adapter = _SeedCaptureAdapter()

    # Disturb global RNG state between preview calls to verify internal seeding.
    torch.manual_seed(100)
    preview_generator.generate(adapter=adapter, step=1)
    _ = torch.rand(8)
    preview_generator.generate(adapter=adapter, step=2)

    assert len(adapter.random_values) == 2
    assert adapter.random_values[0] == adapter.random_values[1]
