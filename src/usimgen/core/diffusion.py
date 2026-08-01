from dataclasses import dataclass

import torch
from diffusers import DDPMScheduler

from usimgen.core.execution import ExecutionContext


@dataclass(frozen=True, slots=True)
class DiffusionTrainingSample:
    """拡散学習のモデル入力、教師noise、時刻をまとめた値。"""

    noisy_state: torch.Tensor
    target_noise: torch.Tensor
    timesteps: torch.Tensor


@dataclass(slots=True)
class DiffusionTrainingProcess:
    """noise、時刻、加算済み状態を決められた順序で生成する。"""

    scheduler: DDPMScheduler
    execution_context: ExecutionContext

    def prepare(self, clean_state: torch.Tensor) -> DiffusionTrainingSample:
        noise = torch.randn(
            clean_state.shape,
            device=clean_state.device,
            dtype=clean_state.dtype,
            generator=self.execution_context.generator,
        )
        timesteps = torch.randint(
            low=0,
            high=self.scheduler.config.num_train_timesteps,
            size=(clean_state.shape[0],),
            device=clean_state.device,
            dtype=torch.long,
            generator=self.execution_context.generator,
        )
        noisy_state = self.scheduler.add_noise(clean_state, noise, timesteps)
        return DiffusionTrainingSample(
            noisy_state=noisy_state,
            target_noise=noise,
            timesteps=timesteps,
        )
