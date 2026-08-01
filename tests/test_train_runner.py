import json
from pathlib import Path

import pytest
import torch

from usimgen.config.schema import (
    DataConfig,
    ExperimentConfig,
    InferConfig,
    SCPDiffMethodConfig,
    SDMMethodConfig,
    TrainConfig,
)
from usimgen.core.interfaces import TrainingProgress, TrainStepResult
from usimgen.runners import benchmark as benchmark_runner
from usimgen.runners import train as train_runner


class _DummyAdapter:
    def __init__(self, *, gradient_accumulation_steps: int = 1) -> None:
        self.seen: list[int] = []
        self.saved: list[str] = []
        self.loaded: list[str] = []
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.micro_step = 0
        self.optimizer_step = 0
        self.samples_seen = 0
        self.resume_to_progress = TrainingProgress(0, 0, 0)

    def train_step(self, batch: int) -> TrainStepResult:
        self.seen.append(batch)
        self.micro_step += 1
        self.samples_seen += 1
        did_optimizer_step = self.micro_step % self.gradient_accumulation_steps == 0
        if did_optimizer_step:
            self.optimizer_step += 1
        return TrainStepResult(
            metrics={"loss": float(batch)} if did_optimizer_step else {},
            did_optimizer_step=did_optimizer_step,
            micro_step=self.micro_step,
            optimizer_step=self.optimizer_step,
            samples_seen=self.samples_seen,
        )

    def validation_step(self, batch: int) -> dict[str, float]:
        return {"loss": float(batch)}

    def load_checkpoint(
        self,
        checkpoint_path: str,
        *,
        load_training_state: bool = True,
    ) -> dict | None:
        assert load_training_state
        self.loaded.append(checkpoint_path)
        self.micro_step = self.resume_to_progress.micro_step
        self.optimizer_step = self.resume_to_progress.optimizer_step
        self.samples_seen = self.resume_to_progress.samples_seen
        return None

    def save_checkpoint(
        self,
        checkpoint_path: str,
        *,
        data_sampler_state: dict | None = None,
    ) -> None:
        del data_sampler_state
        self.saved.append(checkpoint_path)

    def infer(self, batch, use_ema: bool | None = None):  # pragma: no cover
        del use_ema
        raise NotImplementedError

    def get_training_progress(self) -> TrainingProgress:
        return TrainingProgress(
            micro_step=self.micro_step,
            optimizer_step=self.optimizer_step,
            samples_seen=self.samples_seen,
        )


def _build_config(
    tmp_path: Path,
    *,
    max_steps: int,
    gradient_accumulation_steps: int = 1,
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test_train_runner",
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
            max_steps=max_steps,
            gradient_accumulation_steps=gradient_accumulation_steps,
            log_every=1,
            save_every=2,
            learning_rate=1e-4,
            tensorboard_enabled=False,
            preview_enabled=False,
        ),
    )


def test_run_train_rejects_fp16_on_cpu_before_data_or_adapter_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _build_config(tmp_path, max_steps=1)
    config.train.mixed_precision = "fp16"
    monkeypatch.setattr(
        train_runner,
        "resolve_execution_device",
        lambda: torch.device("cpu"),
    )

    def _unexpected_call(*args, **kwargs):
        del args, kwargs
        raise AssertionError("精度検証前にデータまたはアダプターを構築しました")

    monkeypatch.setattr(train_runner, "build_dataloader", _unexpected_call)
    monkeypatch.setattr(train_runner, "build_method_adapter", _unexpected_call)

    with pytest.raises(ValueError, match="CUDA"):
        train_runner.run_train(config)


def test_run_train_counts_max_steps_as_optimizer_updates(tmp_path: Path, monkeypatch) -> None:
    adapter = _DummyAdapter(gradient_accumulation_steps=2)
    monkeypatch.setattr(train_runner, "build_dataloader", lambda *args, **kwargs: [1, 2])
    monkeypatch.setattr(train_runner, "build_method_adapter", lambda *args, **kwargs: adapter)

    config = _build_config(tmp_path, max_steps=3, gradient_accumulation_steps=2)
    train_runner.run_train(config)

    assert adapter.seen == [1, 2, 1, 2, 1, 2]
    assert adapter.get_training_progress() == TrainingProgress(
        micro_step=6,
        optimizer_step=3,
        samples_seen=6,
    )


def test_run_train_rejects_scp_diff_before_data_or_model_build(tmp_path: Path, monkeypatch) -> None:
    config = _build_config(tmp_path, max_steps=1)
    config.method = SCPDiffMethodConfig(
        base_unet_pretrained_model_name_or_path="dummy/unet",
        base_unet_fixed_context_source="none",
    )

    def _unexpected_call(*args, **kwargs):
        del args, kwargs
        raise AssertionError("SCP-Diffの拒否前にデータまたはモデルを構築しました")

    monkeypatch.setattr(train_runner, "build_dataloader", _unexpected_call)
    monkeypatch.setattr(train_runner, "build_method_adapter", _unexpected_call)

    with pytest.raises(NotImplementedError, match="SCP-Diffは学習非対応"):
        train_runner.run_train(config)


def test_run_train_triggers_preview_on_save_every(tmp_path: Path, monkeypatch) -> None:
    adapter = _DummyAdapter(gradient_accumulation_steps=2)
    preview_calls: list[int] = []
    logged_steps: list[int] = []

    class _DummyPreviewGenerator:
        def __init__(self, *, config, output_dir) -> None:
            del config, output_dir

        def generate(self, *, adapter, step: int) -> None:
            del adapter
            preview_calls.append(step)

    class _DummyLogger:
        def __init__(self, *, log_dir, enabled) -> None:
            del log_dir, enabled

        def log_metrics(
            self, *, step: int, metrics: dict[str, float], prefix: str = "train"
        ) -> None:
            del metrics, prefix
            logged_steps.append(step)

        def close(self) -> None:
            return

    monkeypatch.setattr(train_runner, "build_dataloader", lambda *args, **kwargs: [1, 2])
    monkeypatch.setattr(train_runner, "build_method_adapter", lambda *args, **kwargs: adapter)
    monkeypatch.setattr(train_runner, "TrainPreviewGenerator", _DummyPreviewGenerator)
    monkeypatch.setattr(train_runner, "TrainTensorBoardLogger", _DummyLogger)

    config = _build_config(tmp_path, max_steps=3, gradient_accumulation_steps=2)
    config.train.preview_enabled = True
    config.train.tensorboard_enabled = True
    train_runner.run_train(config)

    assert adapter.seen == [1, 2, 1, 2, 1, 2]
    assert logged_steps == [1, 2, 3]
    assert preview_calls == [2]


def test_run_train_resumes_from_checkpoint_and_uses_resumed_step(
    tmp_path: Path, monkeypatch
) -> None:
    adapter = _DummyAdapter(gradient_accumulation_steps=2)
    adapter.resume_to_progress = TrainingProgress(
        micro_step=6,
        optimizer_step=3,
        samples_seen=6,
    )
    preview_calls: list[int] = []

    class _DummyPreviewGenerator:
        def __init__(self, *, config, output_dir) -> None:
            del config, output_dir

        def generate(self, *, adapter, step: int) -> None:
            del adapter
            preview_calls.append(step)

    class _DummyLogger:
        def __init__(self, *, log_dir, enabled) -> None:
            del log_dir, enabled

        def log_metrics(
            self, *, step: int, metrics: dict[str, float], prefix: str = "train"
        ) -> None:
            del step, metrics, prefix

        def close(self) -> None:
            return

    monkeypatch.setattr(train_runner, "build_dataloader", lambda *args, **kwargs: [1, 2])
    monkeypatch.setattr(train_runner, "build_method_adapter", lambda *args, **kwargs: adapter)
    monkeypatch.setattr(train_runner, "TrainPreviewGenerator", _DummyPreviewGenerator)
    monkeypatch.setattr(train_runner, "TrainTensorBoardLogger", _DummyLogger)

    config = _build_config(tmp_path, max_steps=5, gradient_accumulation_steps=2)
    config.train.preview_enabled = True
    config.train.tensorboard_enabled = True
    config.train.resume_checkpoint_path = tmp_path / "resume.pt"

    train_runner.run_train(config)

    assert adapter.loaded == [str(config.train.resume_checkpoint_path)]
    assert adapter.seen == [1, 2, 1, 2]
    assert adapter.get_training_progress() == TrainingProgress(
        micro_step=10,
        optimizer_step=5,
        samples_seen=10,
    )
    assert preview_calls == [4]
    assert any(path.endswith("step_00000004.pt") for path in adapter.saved)


def test_run_train_saves_only_latest_checkpoint_when_policy_is_latest_only(
    tmp_path: Path, monkeypatch
) -> None:
    adapter = _DummyAdapter()

    class _DummyPreviewGenerator:
        def __init__(self, *, config, output_dir) -> None:
            del config, output_dir

        def generate(self, *, adapter, step: int) -> None:
            del adapter, step

    class _DummyLogger:
        def __init__(self, *, log_dir, enabled) -> None:
            del log_dir, enabled

        def log_metrics(
            self, *, step: int, metrics: dict[str, float], prefix: str = "train"
        ) -> None:
            del step, metrics, prefix

        def close(self) -> None:
            return

    monkeypatch.setattr(train_runner, "build_dataloader", lambda *args, **kwargs: [1, 2])
    monkeypatch.setattr(train_runner, "build_method_adapter", lambda *args, **kwargs: adapter)
    monkeypatch.setattr(train_runner, "TrainPreviewGenerator", _DummyPreviewGenerator)
    monkeypatch.setattr(train_runner, "TrainTensorBoardLogger", _DummyLogger)

    config = _build_config(tmp_path, max_steps=5)
    config.train.checkpoint_policy = "latest_only"
    train_runner.run_train(config)

    assert adapter.saved == [
        str(config.train.output_dir / "latest.pt"),
        str(config.train.output_dir / "latest.pt"),
        str(config.train.output_dir / "latest.pt"),
    ]


def test_run_train_saves_latest_and_best_checkpoints_independently(
    tmp_path: Path, monkeypatch
) -> None:
    adapter = _DummyAdapter()

    class _DummyPreviewGenerator:
        def __init__(self, *, config, output_dir) -> None:
            del config, output_dir

        def generate(self, *, adapter, step: int) -> None:
            del adapter, step

    class _DummyValidationMonitor:
        def __init__(self, *, config, output_dir) -> None:
            del config, output_dir

        def should_run(self, step: int) -> bool:
            return step in {2, 3, 4}

        def evaluate(self, *, adapter, step: int) -> dict[str, float]:
            del adapter
            losses = {2: 5.0, 3: 2.0, 4: 4.0}
            return {"loss": losses[step]}

    class _DummyLogger:
        def __init__(self, *, log_dir, enabled) -> None:
            del log_dir, enabled

        def log_metrics(
            self, *, step: int, metrics: dict[str, float], prefix: str = "train"
        ) -> None:
            del step, metrics, prefix

        def close(self) -> None:
            return

    monkeypatch.setattr(train_runner, "build_dataloader", lambda *args, **kwargs: [1, 2])
    monkeypatch.setattr(train_runner, "build_method_adapter", lambda *args, **kwargs: adapter)
    monkeypatch.setattr(train_runner, "TrainPreviewGenerator", _DummyPreviewGenerator)
    monkeypatch.setattr(train_runner, "TrainValidationMonitor", _DummyValidationMonitor)
    monkeypatch.setattr(train_runner, "TrainTensorBoardLogger", _DummyLogger)

    config = _build_config(tmp_path, max_steps=5)
    config.train.checkpoint_policy = "latest+best"
    config.train.validation_every = 1
    config.train.save_every = 4
    train_runner.run_train(config)

    assert adapter.saved == [
        str(config.train.output_dir / "best.pt"),
        str(config.train.output_dir / "best.pt"),
        str(config.train.output_dir / "latest.pt"),
        str(config.train.output_dir / "latest.pt"),
    ]

    best_metadata = json.loads((config.train.output_dir / "best.json").read_text(encoding="utf-8"))
    assert best_metadata == {
        "step": 3,
        "metric": "loss",
        "mode": "min",
        "score": 2.0,
    }


def test_run_train_rejects_latest_best_without_validation(tmp_path: Path) -> None:
    config = _build_config(tmp_path, max_steps=1)
    config.train.checkpoint_policy = "latest+best"

    try:
        train_runner.run_train(config)
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("latest+best で validation 無効を拒否しませんでした")

    assert "validation_every" in message


def test_run_train_triggers_validation_on_schedule(tmp_path: Path, monkeypatch) -> None:
    adapter = _DummyAdapter(gradient_accumulation_steps=2)
    validation_calls: list[int] = []
    logged_prefixes: list[str] = []

    class _DummyPreviewGenerator:
        def __init__(self, *, config, output_dir) -> None:
            del config, output_dir

        def generate(self, *, adapter, step: int) -> None:
            del adapter, step

    class _DummyValidationMonitor:
        def __init__(self, *, config, output_dir) -> None:
            del config, output_dir

        def should_run(self, step: int) -> bool:
            return step in {2, 4}

        def evaluate(self, *, adapter, step: int) -> dict[str, float]:
            del adapter
            validation_calls.append(step)
            return {"loss": float(step), "fid": 10.0 + step}

    class _DummyLogger:
        def __init__(self, *, log_dir, enabled) -> None:
            del log_dir, enabled

        def log_metrics(
            self, *, step: int, metrics: dict[str, float], prefix: str = "train"
        ) -> None:
            del step, metrics
            logged_prefixes.append(prefix)

        def close(self) -> None:
            return

    monkeypatch.setattr(train_runner, "build_dataloader", lambda *args, **kwargs: [1, 2])
    monkeypatch.setattr(train_runner, "build_method_adapter", lambda *args, **kwargs: adapter)
    monkeypatch.setattr(train_runner, "TrainPreviewGenerator", _DummyPreviewGenerator)
    monkeypatch.setattr(train_runner, "TrainValidationMonitor", _DummyValidationMonitor)
    monkeypatch.setattr(train_runner, "TrainTensorBoardLogger", _DummyLogger)

    config = _build_config(tmp_path, max_steps=5, gradient_accumulation_steps=2)
    config.train.validation_every = 2
    train_runner.run_train(config)

    assert validation_calls == [2, 4]
    assert len(adapter.seen) == 10
    assert "validation" in logged_prefixes


def test_benchmark_passes_trained_checkpoint_to_infer_without_mutating_original_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _build_config(tmp_path, max_steps=1)
    original_checkpoint = tmp_path / "configured.pt"
    trained_checkpoint = tmp_path / "trained" / "latest.pt"
    config.infer = InferConfig(
        checkpoint_path=original_checkpoint,
        output_dir=tmp_path / "infer",
        num_samples=1,
    )
    train_configs: list[ExperimentConfig] = []
    infer_configs: list[ExperimentConfig] = []

    def _run_train(experiment_config: ExperimentConfig) -> Path:
        train_configs.append(experiment_config)
        return trained_checkpoint

    def _run_infer(experiment_config: ExperimentConfig) -> int:
        infer_configs.append(experiment_config)
        return 1

    monkeypatch.setattr(benchmark_runner, "run_train", _run_train)
    monkeypatch.setattr(benchmark_runner, "run_infer", _run_infer)

    row = benchmark_runner._run_experiment(
        config,
        skip_train=False,
        skip_infer=False,
        skip_eval=True,
    )

    assert len(train_configs) == 1
    assert len(infer_configs) == 1
    assert train_configs[0] is not config
    assert infer_configs[0] is not config
    assert infer_configs[0].infer is not config.infer
    assert infer_configs[0].infer.checkpoint_path == trained_checkpoint.resolve()
    assert config.infer.checkpoint_path == original_checkpoint
    assert row["checkpoint_path"] == str(trained_checkpoint.resolve())
    assert row["generated_samples"] == "1"
