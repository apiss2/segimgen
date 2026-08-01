import json
from pathlib import Path

import torch

from usimgen.config.schema import DataConfig, ExperimentConfig, SDMMethodConfig, TrainConfig
from usimgen.utils import validation_monitor as validation_monitor_module


class _DummyAdapter:
    def validation_step(self, batch):
        value = float(batch["image"][0, 0, 0, 0].item())
        return {"loss": value}

    def infer(self, batch, use_ema: bool | None = None):
        del use_ema
        return {"generated_image": batch["image"].clone()}


class _FakeAccumulator:
    def __init__(self, requested_metrics, device, clip_model_name_or_path):
        del requested_metrics, device, clip_model_name_or_path
        self.calls = 0

    def update(self, *, real_batch: torch.Tensor, generated_batch: torch.Tensor) -> None:
        del real_batch, generated_batch
        self.calls += 1

    def finalize(self) -> dict[str, float]:
        return {"fid": 12.5, "clip_similarity": 0.875}


def _build_config(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test_validation_monitor",
        method=SDMMethodConfig(channel_mult=(1, 1)),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=tmp_path,
            image_size=16,
            num_classes=4,
            batch_size=1,
            num_workers=0,
        ),
        train=TrainConfig(
            output_dir=tmp_path / "out",
            max_steps=10,
            log_every=1,
            save_every=10,
            learning_rate=1e-4,
            validation_every=2,
            validation_batch_size=1,
            validation_num_loss_batches=2,
            validation_num_samples=2,
            validation_metrics=["fid", "clip_similarity"],
        ),
    )


def test_validation_monitor_aggregates_metrics_and_writes_json(tmp_path: Path, monkeypatch) -> None:
    batches = [
        {"image": torch.full((1, 1, 4, 4), 1.0)},
        {"image": torch.full((1, 1, 4, 4), 3.0)},
        {"image": torch.full((1, 1, 4, 4), 5.0)},
    ]

    monkeypatch.setattr(
        validation_monitor_module,
        "build_dataloader",
        lambda *args, **kwargs: list(batches),
    )
    monkeypatch.setattr(validation_monitor_module, "PairedMetricAccumulator", _FakeAccumulator)

    config = _build_config(tmp_path)
    monitor = validation_monitor_module.TrainValidationMonitor(
        config=config,
        output_dir=tmp_path / "out",
    )

    metrics = monitor.evaluate(adapter=_DummyAdapter(), step=2)

    assert metrics["loss"] == 2.0
    assert metrics["fid"] == 12.5
    assert metrics["clip_similarity"] == 0.875

    metrics_path = tmp_path / "out" / "validation" / "step_00000002.json"
    assert metrics_path.exists()
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert payload["step"] == 2
    assert payload["loss"] == 2.0


def test_validation_monitor_schedule_check(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    monitor = validation_monitor_module.TrainValidationMonitor(
        config=config,
        output_dir=tmp_path / "out",
    )

    assert monitor.should_run(1) is False
    assert monitor.should_run(2) is True
