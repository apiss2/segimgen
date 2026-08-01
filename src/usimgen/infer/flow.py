from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import torch

from usimgen.config.schema import ExperimentConfig
from usimgen.core.flow import FlowDirection
from usimgen.core.interfaces import Batch
from usimgen.infer.solvers import resolve_sampler, run_flow_sampling


@dataclass(frozen=True, slots=True)
class FlowSamplingPlan:
    """手法が用意し、共通Flow推論部品が積分する初期状態。"""

    state: torch.Tensor
    batch: Batch
    direction: FlowDirection


class FlowSamplingMethod(Protocol):
    config: ExperimentConfig

    def prepare_flow_sampling(
        self,
        batch: Batch,
        *,
        initial_noise: torch.Tensor | None,
    ) -> FlowSamplingPlan: ...

    def predict_for_sampling(
        self,
        state: torch.Tensor,
        time_or_step: float,
        batch: Batch,
    ) -> torch.Tensor: ...

    def finish_flow_sampling(
        self,
        state: torch.Tensor,
        batch: Batch,
    ) -> Mapping[str, torch.Tensor]: ...


class FlowInferenceEngine:
    """Methodが明示した時間方向でEuler法またはHeun法を実行する。"""

    def sample(
        self,
        method: FlowSamplingMethod,
        batch: Batch,
        *,
        initial_noise: torch.Tensor | None,
        show_progress: bool = True,
    ) -> dict[str, torch.Tensor]:
        plan = method.prepare_flow_sampling(batch, initial_noise=initial_noise)
        infer_config = method.config.infer
        steps = infer_config.num_inference_steps if infer_config is not None else 20
        sampler = resolve_sampler(
            method.config.method.name,
            infer_config.sampler if infer_config is not None else None,
        )
        state = run_flow_sampling(
            sampler=sampler,
            state=plan.state,
            steps=steps,
            direction=plan.direction,
            velocity_fn=lambda current, time: method.predict_for_sampling(
                current,
                time,
                plan.batch,
            ),
            show_progress=show_progress,
        )
        return dict(method.finish_flow_sampling(state, plan.batch))
