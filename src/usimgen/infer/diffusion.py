from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from diffusers import DDPMScheduler

from usimgen.core.execution import ExecutionContext
from usimgen.core.interfaces import Batch
from usimgen.infer.noise import resolve_initial_noise
from usimgen.infer.solvers import (
    DiffusionScheduler,
    build_diffusion_scheduler,
    resolve_sampler,
    run_diffusion_sampling,
)


@dataclass(frozen=True, slots=True)
class PreparedSampling:
    """拡散反復へ渡す初期状態と、必要なら制限した時刻列。"""

    state: torch.Tensor
    timesteps: torch.Tensor | None = None


class SamplingPlan(Protocol):
    """推論スケジューラ設定後に初期状態を準備する戦略。"""

    def prepare(
        self,
        *,
        scheduler: DiffusionScheduler,
        shape: Sequence[int],
        batch: Batch,
        execution_context: ExecutionContext,
    ) -> PreparedSampling: ...


class DiffusionSamplingMethod(Protocol):
    """拡散反復中のモデル予測だけを提供する手法側の契約。"""

    def predict_for_sampling(
        self,
        state: torch.Tensor,
        time_or_step: torch.Tensor,
        batch: Batch,
    ) -> torch.Tensor: ...


@dataclass(frozen=True, slots=True)
class GaussianSamplingPlan:
    """標準正規分布から通常の拡散初期状態を作る。"""

    initial_noise: torch.Tensor | None = None
    dtype: torch.dtype = torch.float32

    def prepare(
        self,
        *,
        scheduler: DiffusionScheduler,
        shape: Sequence[int],
        batch: Batch,
        execution_context: ExecutionContext,
    ) -> PreparedSampling:
        del batch
        noise = resolve_initial_noise(
            self.initial_noise,
            shape=shape,
            device=execution_context.device,
            dtype=self.dtype,
            generator=execution_context.generator,
        )
        return PreparedSampling(state=noise * scheduler.init_noise_sigma)


@dataclass(slots=True)
class DiffusionInferenceEngine:
    """手法に依存しない拡散スケジューラの構築と反復を管理する。"""

    method_name: str
    training_scheduler: DDPMScheduler
    execution_context: ExecutionContext

    def sample(
        self,
        method: DiffusionSamplingMethod,
        batch: Batch,
        *,
        plan: SamplingPlan,
        shape: Sequence[int],
        num_inference_steps: int,
        sampler: str | None = None,
        solver_order: int = 2,
        eta: float = 0.0,
        show_progress: bool = True,
    ) -> torch.Tensor:
        resolved_sampler = resolve_sampler(self.method_name, sampler)
        scheduler = build_diffusion_scheduler(
            sampler=resolved_sampler,
            training_scheduler=self.training_scheduler,
            solver_order=solver_order,
        )
        scheduler.set_timesteps(
            num_inference_steps,
            device=self.execution_context.device,
        )
        prepared = plan.prepare(
            scheduler=scheduler,
            shape=shape,
            batch=batch,
            execution_context=self.execution_context,
        )

        def _predict(
            scaled_state: torch.Tensor,
            time_or_step: torch.Tensor,
        ) -> torch.Tensor:
            with self.execution_context.autocast():
                prediction = method.predict_for_sampling(
                    scaled_state,
                    time_or_step,
                    batch,
                )
            return prediction.to(dtype=scaled_state.dtype)

        return run_diffusion_sampling(
            sampler=resolved_sampler,
            scheduler=scheduler,
            latents=prepared.state,
            predict_noise=_predict,
            generator=self.execution_context.generator,
            eta=eta,
            timesteps=prepared.timesteps,
            show_progress=show_progress,
        )
