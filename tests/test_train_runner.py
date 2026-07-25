import json
from pathlib import Path

import pytest

from usimgen.config.schema import (
    DataConfig,
    ExperimentConfig,
    InferConfig,
    MethodConfig,
    TrainConfig,
)
from usimgen.runners import benchmark as benchmark_runner
from usimgen.runners import train as train_runner


class _DummyAdapter:
    def __init__(self) -> None:
        self.seen: list[int] = []
        self.saved: list[str] = []
        self.loaded: list[str] = []
        self.global_step = 0
        self.resume_to_step = 0

    def train_step(self, batch: int) -> dict[str, float]:
        self.seen.append(batch)
        self.global_step += 1
        return {"loss": float(batch)}

    def validation_step(self, batch: int) -> dict[str, float]:
        return {"loss": float(batch)}

    def load_checkpoint(self, checkpoint_path: str) -> None:
        self.loaded.append(checkpoint_path)
        self.global_step = self.resume_to_step

    def save_checkpoint(self, checkpoint_path: str) -> None:
        self.saved.append(checkpoint_path)

    def infer(self, batch, use_ema: bool | None = None):  # pragma: no cover
        del use_ema
        raise NotImplementedError

    def get_global_step(self) -> int:
        return self.global_step


def _build_config(tmp_path: Path, *, max_steps: int) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test_train_runner",
        method=MethodConfig(name="sdm", params={}),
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
            log_every=1,
            save_every=2,
            learning_rate=1e-4,
            tensorboard_enabled=False,
            preview_enabled=False,
        ),
    )


def test_run_train_reiterates_dataloader_until_max_steps(tmp_path: Path, monkeypatch) -> None:
    adapter = _DummyAdapter()
    monkeypatch.setattr(train_runner, "build_dataloader", lambda *args, **kwargs: [1, 2])
    monkeypatch.setattr(train_runner, "build_method_adapter", lambda *args, **kwargs: adapter)

    config = _build_config(tmp_path, max_steps=5)
    train_runner.run_train(config)

    assert len(adapter.seen) == 5
    assert adapter.seen == [1, 2, 1, 2, 1]


def test_run_train_rejects_scp_diff_before_data_or_model_build(tmp_path: Path, monkeypatch) -> None:
    config = _build_config(tmp_path, max_steps=1)
    config.method = MethodConfig(name="scp_diff", params={})

    def _unexpected_call(*args, **kwargs):
        del args, kwargs
        raise AssertionError("SCP-Diffの拒否前にデータまたはモデルを構築しました")

    monkeypatch.setattr(train_runner, "build_dataloader", _unexpected_call)
    monkeypatch.setattr(train_runner, "build_method_adapter", _unexpected_call)

    with pytest.raises(NotImplementedError, match="SCP-Diffは学習非対応"):
        train_runner.run_train(config)


def test_run_train_triggers_preview_on_save_every(tmp_path: Path, monkeypatch) -> None:
    adapter = _DummyAdapter()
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

    config = _build_config(tmp_path, max_steps=5)
    config.train.preview_enabled = True
    config.train.tensorboard_enabled = True
    train_runner.run_train(config)

    assert preview_calls == [2, 4]


def test_run_train_resumes_from_checkpoint_and_uses_resumed_step(
    tmp_path: Path, monkeypatch
) -> None:
    adapter = _DummyAdapter()
    adapter.resume_to_step = 3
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

    config = _build_config(tmp_path, max_steps=5)
    config.train.preview_enabled = True
    config.train.tensorboard_enabled = True
    config.train.resume_checkpoint_path = tmp_path / "resume.pt"

    train_runner.run_train(config)

    assert adapter.loaded == [str(config.train.resume_checkpoint_path)]
    assert adapter.seen == [1, 2]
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
    adapter = _DummyAdapter()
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

    config = _build_config(tmp_path, max_steps=5)
    config.train.validation_every = 2
    train_runner.run_train(config)

    assert validation_calls == [2, 4]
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
