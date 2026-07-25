from abc import ABC, abstractmethod
from collections.abc import Mapping

import torch

BatchValue = torch.Tensor | list[str]
Batch = dict[str, BatchValue]
ScalarMetrics = dict[str, float]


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
    def train_step(self, batch: Batch) -> ScalarMetrics:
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

    @abstractmethod
    def load_checkpoint(
        self,
        checkpoint_path: str,
        *,
        load_training_state: bool = True,
    ) -> None:
        pass

    @abstractmethod
    def save_checkpoint(self, checkpoint_path: str) -> None:
        pass

    def get_global_step(self) -> int:
        return int(getattr(self, "global_step", 0))
