from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import torch

if TYPE_CHECKING:
    from usimgen.core.execution import ExecutionContext

BatchValue = torch.Tensor | list[str]
Batch = dict[str, BatchValue]
ScalarMetrics = dict[str, float]


@dataclass(frozen=True, slots=True)
class LossOutput:
    """手法固有の損失と、その内訳を学習エンジンへ渡す。"""

    loss: torch.Tensor
    metrics: Mapping[str, torch.Tensor | float] = field(default_factory=dict)


class Method(Protocol):
    """学習・推論基盤が手法実装へ要求する最小契約。"""

    def build_modules(self, context: ExecutionContext) -> None: ...

    def compute_loss(self, batch: Batch) -> LossOutput: ...

    def predict_for_sampling(
        self,
        state: torch.Tensor,
        time_or_step: object,
        batch: Batch,
    ) -> torch.Tensor: ...

    def trainable_parameters(self) -> Iterable[torch.nn.Parameter]: ...

    def checkpoint_modules(self) -> Mapping[str, torch.nn.Module]: ...

    def extra_state_dict(self) -> dict[str, object]: ...

    def load_extra_state_dict(self, state: Mapping[str, object]) -> None: ...


@dataclass(frozen=True, slots=True)
class TrainingProgress:
    micro_step: int
    optimizer_step: int
    samples_seen: int


@dataclass(frozen=True, slots=True)
class TrainStepResult:
    metrics: ScalarMetrics
    did_optimizer_step: bool
    micro_step: int
    optimizer_step: int
    samples_seen: int

    @property
    def progress(self) -> TrainingProgress:
        return TrainingProgress(
            micro_step=self.micro_step,
            optimizer_step=self.optimizer_step,
            samples_seen=self.samples_seen,
        )


def resolve_batch_size(batch: Mapping[str, BatchValue]) -> int:
    batch_size: int | None = None
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                raise ValueError(f"バッチ値 '{key}' はバッチ次元を持つ必要があります")
            value_size = int(value.shape[0])
        elif isinstance(value, list) and all(isinstance(item, str) for item in value):
            value_size = len(value)
        else:
            raise TypeError(f"未対応のバッチ値です: {key}")

        if batch_size is None:
            batch_size = value_size
        elif value_size != batch_size:
            raise ValueError(
                f"バッチ内の件数が一致しません: expected={batch_size}, {key}={value_size}"
            )

    if batch_size is None:
        raise ValueError("バッチが空です")
    return batch_size


def slice_batch(batch: Mapping[str, BatchValue], num_samples: int) -> Batch:
    if num_samples < 0:
        raise ValueError("num_samplesは0以上である必要があります")

    batch_size = resolve_batch_size(batch)
    take_count = min(num_samples, batch_size)
    sliced: Batch = {}
    for key, value in batch.items():
        sliced[key] = value[:take_count]
    return sliced


class MethodAdapter(ABC):
    @abstractmethod
    def build(self) -> None:
        pass

    @abstractmethod
    def train_step(self, batch: Batch) -> TrainStepResult:
        pass

    @abstractmethod
    def validation_step(self, batch: Batch) -> ScalarMetrics:
        pass

    @abstractmethod
    def infer(
        self,
        batch: Batch,
        use_ema: bool | None = None,
        *,
        initial_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pass

    def load_checkpoint(
        self,
        checkpoint_path: str,
        *,
        load_training_state: bool = True,
    ) -> dict[str, Any] | None:
        training_engine = getattr(self, "training_engine", None)
        if training_engine is not None:
            return training_engine.load_checkpoint(
                checkpoint_path,
                load_training_state=load_training_state,
            )

        from usimgen.core.checkpoint import CheckpointManager

        return CheckpointManager(self).load(
            checkpoint_path,
            load_training_state=load_training_state,
        )

    def save_checkpoint(
        self,
        checkpoint_path: str,
        *,
        data_sampler_state: Mapping[str, Any] | None = None,
    ) -> None:
        training_engine = getattr(self, "training_engine", None)
        if training_engine is not None:
            training_engine.save_checkpoint(
                checkpoint_path,
                data_sampler_state=data_sampler_state,
            )
            return

        from usimgen.core.checkpoint import CheckpointManager

        CheckpointManager(self).save(
            checkpoint_path,
            data_sampler_state=data_sampler_state,
        )

    def checkpoint_method_name(self) -> str:
        return self.config.method.name

    def checkpoint_model_config(self) -> dict[str, Any]:
        from usimgen.core.checkpoint import build_model_config

        return build_model_config(
            self.config,
            method_name=self.checkpoint_method_name(),
        )

    def checkpoint_model_modules(self) -> Mapping[str, torch.nn.Module]:
        modules: dict[str, torch.nn.Module] = {"model": self.model}
        autoencoder = getattr(self, "autoencoder", None)
        if autoencoder is not None and not getattr(self, "freeze_vae", True):
            modules["autoencoder"] = autoencoder
        return modules

    def checkpoint_method_extra_state(self) -> dict[str, Any]:
        return {}

    def load_checkpoint_method_extra_state(
        self,
        state: Mapping[str, Any],
        *,
        load_training_state: bool,
    ) -> None:
        del load_training_state
        if state:
            raise ValueError("この手法はmethod_extra_stateを持ちません")

    def get_training_progress(self) -> TrainingProgress:
        training_engine = getattr(self, "training_engine", None)
        if training_engine is not None:
            return training_engine.get_training_progress()

        optimization = getattr(self, "optimization", None)
        if optimization is None:
            return TrainingProgress(micro_step=0, optimizer_step=0, samples_seen=0)
        return optimization.get_training_progress()
