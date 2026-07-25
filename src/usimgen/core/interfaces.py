from abc import ABC, abstractmethod

import torch

Batch = dict[str, torch.Tensor]
ScalarMetrics = dict[str, float]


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
