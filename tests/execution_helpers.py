import torch

from usimgen.core.execution import ExecutionContext


def build_cpu_execution_context(*, seed: int = 0) -> ExecutionContext:
    return ExecutionContext.create(
        device=torch.device("cpu"),
        mixed_precision="no",
        seed=seed,
    )
