from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class FlowDirection:
    """Flow ODEを積分する時間区間を明示する。"""

    start: float
    end: float

    def __post_init__(self) -> None:
        if self.start == self.end:
            raise ValueError("Flowの開始時刻と終了時刻は異なる必要があります")


FORWARD_FLOW = FlowDirection(start=0.0, end=1.0)
REVERSE_FLOW = FlowDirection(start=1.0, end=0.0)


@dataclass(frozen=True, slots=True)
class FlowTrainingSample:
    state: torch.Tensor
    target_velocity: torch.Tensor
    time: torch.Tensor


@dataclass(frozen=True, slots=True)
class LinearFlowPath:
    """始点から終点への線形Flow学習標本を生成する。"""

    direction: FlowDirection = FORWARD_FLOW

    def sample(
        self,
        *,
        source: torch.Tensor,
        target: torch.Tensor,
        generator: torch.Generator,
    ) -> FlowTrainingSample:
        unit_time = torch.rand(
            (target.shape[0],),
            device=target.device,
            generator=generator,
        )
        time = self.direction.start + unit_time * (self.direction.end - self.direction.start)
        progress = self._progress(time)
        progress_view = progress.view(-1, 1, 1, 1)
        state = progress_view * target + (1.0 - progress_view) * source
        duration = self.direction.end - self.direction.start
        target_velocity = (target - source) / duration
        return FlowTrainingSample(
            state=state,
            target_velocity=target_velocity,
            time=time,
        )

    def _progress(self, time: torch.Tensor) -> torch.Tensor:
        duration = self.direction.end - self.direction.start
        return (time - self.direction.start) / duration


@dataclass(frozen=True, slots=True)
class SymmetricCoupledFlowPath:
    """画像とマスクを逆向きに結合したSymmFlowの学習経路。"""

    sigma_min: float
    direction: FlowDirection = FORWARD_FLOW

    def sample(
        self,
        *,
        image_latent: torch.Tensor,
        mask_latent: torch.Tensor,
        generator: torch.Generator,
    ) -> FlowTrainingSample:
        noise_image = torch.randn(
            image_latent.shape,
            device=image_latent.device,
            dtype=image_latent.dtype,
            generator=generator,
        )
        noise_mask = torch.randn(
            mask_latent.shape,
            device=mask_latent.device,
            dtype=mask_latent.dtype,
            generator=generator,
        )
        unit_time = torch.rand(
            (image_latent.shape[0],),
            device=image_latent.device,
            generator=generator,
        )
        time = self.direction.start + unit_time * (self.direction.end - self.direction.start)
        progress = self._progress(time)
        progress_view = progress.view(-1, 1, 1, 1)
        retained_noise = 1.0 - (1.0 - self.sigma_min) * progress_view

        image_state = retained_noise * noise_image + progress_view * image_latent
        mask_state = retained_noise * mask_latent + progress_view * noise_mask
        duration = self.direction.end - self.direction.start
        image_velocity = (image_latent - (1.0 - self.sigma_min) * noise_image) / duration
        mask_velocity = (noise_mask - (1.0 - self.sigma_min) * mask_latent) / duration
        return FlowTrainingSample(
            state=torch.cat([image_state, mask_state], dim=1),
            target_velocity=torch.cat([image_velocity, mask_velocity], dim=1),
            time=time,
        )

    def _progress(self, time: torch.Tensor) -> torch.Tensor:
        duration = self.direction.end - self.direction.start
        return (time - self.direction.start) / duration
