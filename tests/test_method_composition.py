from collections.abc import Iterable, Mapping
from pathlib import Path

import torch

from tests.execution_helpers import build_cpu_execution_context
from usimgen.config.schema import (
    DataConfig,
    ExperimentConfig,
    InferConfig,
    SemFlowMethodConfig,
    TrainConfig,
)
from usimgen.core.flow import FORWARD_FLOW
from usimgen.core.interfaces import Batch, LossOutput
from usimgen.core.training import TrainingEngine
from usimgen.infer.flow import FlowInferenceEngine, FlowSamplingPlan


class _DummyMethod:
    """エンジンを変更せず追加できる最小のテスト用手法。"""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.ones_(self.model.weight)

    def build_modules(self, context) -> None:  # noqa: ANN001
        self.model.to(context.device)

    def compute_loss(self, batch: Batch) -> LossOutput:
        image = batch["image"]
        assert isinstance(image, torch.Tensor)
        prediction = self.model(image)
        loss = prediction.square().mean()
        return LossOutput(loss=loss)

    def predict_for_sampling(
        self,
        state: torch.Tensor,
        time_or_step: object,
        batch: Batch,
    ) -> torch.Tensor:
        del time_or_step, batch
        weight = self.model.weight.reshape(1)
        return torch.ones_like(state) * weight

    def trainable_parameters(self) -> Iterable[torch.nn.Parameter]:
        return self.model.parameters()

    def checkpoint_modules(self) -> Mapping[str, torch.nn.Module]:
        return {"model": self.model}

    def extra_state_dict(self) -> dict[str, object]:
        return {}

    def load_extra_state_dict(self, state: Mapping[str, object]) -> None:
        if state:
            raise ValueError("ダミー手法は追加状態を持ちません")

    def prepare_flow_sampling(
        self,
        batch: Batch,
        *,
        initial_noise: torch.Tensor | None,
    ) -> FlowSamplingPlan:
        del initial_noise
        image = batch["image"]
        assert isinstance(image, torch.Tensor)
        return FlowSamplingPlan(
            state=torch.zeros_like(image),
            batch=batch,
            direction=FORWARD_FLOW,
        )

    def finish_flow_sampling(
        self,
        state: torch.Tensor,
        batch: Batch,
    ) -> Mapping[str, torch.Tensor]:
        del batch
        return {"generated_image": state}


def _config(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="dummy_method",
        method=SemFlowMethodConfig(model_channels=16),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=tmp_path,
            image_size=8,
            num_classes=2,
            batch_size=1,
            num_workers=0,
        ),
        train=TrainConfig(max_steps=1, learning_rate=1e-3),
        infer=InferConfig(
            checkpoint_path=tmp_path / "unused.pt",
            num_inference_steps=2,
            sampler="euler",
            num_samples=1,
        ),
    )


def test_dummy_method_connects_to_training_and_inference_without_engine_changes(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    context = build_cpu_execution_context()
    method = _DummyMethod(config)
    method.build_modules(context)
    training = TrainingEngine(
        method=method,
        config=config,
        execution_context=context,
        ema_module=method.model,
        ema_enabled=True,
        ema_decay=0.9,
        ema_use_for_infer=True,
        module_training_modes={method.model: True},
    )
    batch: Batch = {"image": torch.ones((1, 1))}

    result = training.train_step(batch)
    with training.ema_scope():
        output = FlowInferenceEngine().sample(
            method,
            batch,
            initial_noise=None,
            show_progress=False,
        )

    assert result.did_optimizer_step
    assert result.optimizer_step == 1
    assert output["generated_image"].shape == (1, 1)
