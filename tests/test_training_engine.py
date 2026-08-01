from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest
import torch

from tests.execution_helpers import build_cpu_execution_context
from usimgen.config.schema import (
    DataConfig,
    ExperimentConfig,
    SemFlowMethodConfig,
    TrainConfig,
)
from usimgen.core.execution import ExecutionContext
from usimgen.core.interfaces import Batch, LossOutput
from usimgen.core.training import TrainingEngine


class _DummyMethod:
    def __init__(self) -> None:
        self.model = torch.nn.Linear(1, 1, bias=False)
        self.model.weight.data.fill_(1.0)
        self.loaded_extra_state: dict[str, object] = {}

    def build_modules(self, context: ExecutionContext) -> None:
        self.model.to(context.device)

    def compute_loss(self, batch: Batch) -> LossOutput:
        inputs = batch["input"]
        targets = batch["target"]
        assert isinstance(inputs, torch.Tensor)
        assert isinstance(targets, torch.Tensor)
        prediction = self.model(inputs)
        loss = torch.nn.functional.mse_loss(prediction, targets)
        return LossOutput(
            loss=loss,
            metrics={"prediction_mean": prediction.mean()},
        )

    def predict_for_sampling(
        self,
        state: torch.Tensor,
        time_or_step: object,
        batch: Batch,
    ) -> torch.Tensor:
        del time_or_step, batch
        return self.model(state)

    def trainable_parameters(self) -> Iterable[torch.nn.Parameter]:
        return self.model.parameters()

    def checkpoint_modules(self) -> Mapping[str, torch.nn.Module]:
        return {"model": self.model}

    def extra_state_dict(self) -> dict[str, object]:
        return {"version": 1}

    def load_extra_state_dict(self, state: Mapping[str, object]) -> None:
        self.loaded_extra_state = dict(state)


def _build_config(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="training_engine_test",
        method=SemFlowMethodConfig(model_channels=1),
        data=DataConfig(
            root_dir=tmp_path,
            image_size=8,
            num_classes=2,
            batch_size=1,
            num_workers=0,
        ),
        train=TrainConfig(
            output_dir=tmp_path,
            max_steps=2,
            gradient_accumulation_steps=2,
            learning_rate=0.1,
            tensorboard_enabled=False,
            preview_enabled=False,
        ),
    )


def _build_engine(tmp_path: Path) -> tuple[_DummyMethod, TrainingEngine]:
    context = build_cpu_execution_context(seed=123)
    method = _DummyMethod()
    method.build_modules(context)
    engine = TrainingEngine(
        method=method,
        config=_build_config(tmp_path),
        execution_context=context,
        ema_module=method.model,
        ema_enabled=True,
        ema_decay=0.5,
        ema_use_for_infer=True,
        module_training_modes={method.model: True},
    )
    return method, engine


def _batch() -> Batch:
    return {
        "input": torch.tensor([[2.0]]),
        "target": torch.tensor([[0.0]]),
    }


def test_training_engine_computes_loss_accumulates_gradients_and_updates_ema(
    tmp_path: Path,
) -> None:
    method, engine = _build_engine(tmp_path)

    validation_metrics = engine.validation_step(_batch())
    assert validation_metrics["loss"] == pytest.approx(4.0)
    assert validation_metrics["prediction_mean"] == pytest.approx(2.0)
    assert method.model.training is False

    first = engine.train_step(_batch())
    weight_before_update = method.model.weight.detach().clone()
    second = engine.train_step(_batch())

    assert first.did_optimizer_step is False
    assert first.metrics == {}
    assert second.did_optimizer_step is True
    assert second.optimizer_step == 1
    assert second.metrics["loss"] == pytest.approx(4.0)
    assert method.model.training is True
    assert not torch.equal(method.model.weight, weight_before_update)

    trained_weight = method.model.weight.detach().clone()
    with engine.ema_scope():
        ema_weight = method.model.weight.detach().clone()
        assert not torch.equal(ema_weight, trained_weight)
    torch.testing.assert_close(method.model.weight, trained_weight)


def test_training_engine_connects_checkpoint_state_after_completed_update(
    tmp_path: Path,
) -> None:
    method, engine = _build_engine(tmp_path)
    checkpoint_path = tmp_path / "engine.pt"

    engine.train_step(_batch())
    with pytest.raises(ValueError, match="オプティマイザー更新完了後"):
        engine.save_checkpoint(checkpoint_path)

    engine.train_step(_batch())
    saved_weight = method.model.weight.detach().clone()
    engine.save_checkpoint(
        checkpoint_path,
        data_sampler_state={"next_batch": 3},
    )

    method.model.weight.data.fill_(99.0)
    sampler_state = engine.load_checkpoint(checkpoint_path)

    assert sampler_state == {"next_batch": 3}
    torch.testing.assert_close(method.model.weight, saved_weight)
    assert method.loaded_extra_state == {"version": 1}
    assert engine.get_training_progress().optimizer_step == 1
