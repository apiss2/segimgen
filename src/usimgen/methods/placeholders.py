from dataclasses import dataclass

import torch

from usimgen.config.schema import ExperimentConfig
from usimgen.core.execution import ExecutionContext
from usimgen.core.interfaces import Batch, MethodAdapter, ScalarMetrics, TrainStepResult
from usimgen.core.registry import register_method


@dataclass
class PlaceholderAdapter(MethodAdapter):
    config: ExperimentConfig
    execution_context: ExecutionContext

    def build(self) -> None:
        return

    def train_step(self, batch: Batch) -> TrainStepResult:
        raise NotImplementedError(
            f"{self.config.method.name} adapter is not implemented yet. "
            "Implement this under src/usimgen/methods/<method_name>/."
        )

    def validation_step(self, batch: Batch) -> ScalarMetrics:
        raise NotImplementedError(
            f"{self.config.method.name} adapter is not implemented yet. "
            "Validation handling is pending."
        )

    def infer(
        self,
        batch: Batch,
        use_ema: bool | None = None,
        *,
        initial_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del use_ema, initial_noise
        raise NotImplementedError(
            f"{self.config.method.name} adapter is not implemented yet. "
            "Implement this under src/usimgen/methods/<method_name>/."
        )

    def load_checkpoint(
        self,
        checkpoint_path: str,
        *,
        load_training_state: bool = True,
    ) -> None:
        del checkpoint_path, load_training_state
        raise NotImplementedError(
            f"{self.config.method.name} adapter is not implemented yet. "
            "Checkpoint handling is pending."
        )

    def save_checkpoint(self, checkpoint_path: str) -> None:
        raise NotImplementedError(
            f"{self.config.method.name} adapter is not implemented yet. "
            "Checkpoint handling is pending."
        )


def _build_placeholder(
    config: ExperimentConfig,
    execution_context: ExecutionContext,
) -> PlaceholderAdapter:
    return PlaceholderAdapter(config=config, execution_context=execution_context)


for method_name in []:
    register_method(method_name, _build_placeholder)
