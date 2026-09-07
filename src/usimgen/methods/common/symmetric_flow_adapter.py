"""SymmFlow系で共有する学習・推論アダプター。"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from usimgen.config.schema import (
    ExperimentConfig,
    SymmFlowLiteMethodConfig,
    SymmFlowMethodConfig,
)
from usimgen.core.execution import ExecutionContext
from usimgen.core.flow import FORWARD_FLOW, SymmetricCoupledFlowPath
from usimgen.core.interfaces import (
    Batch,
    LossOutput,
    MethodAdapter,
    ScalarMetrics,
    TrainStepResult,
)
from usimgen.core.training import TrainingEngine
from usimgen.infer.flow import FlowInferenceEngine, FlowSamplingPlan
from usimgen.infer.noise import resolve_initial_noise
from usimgen.methods.common.conditioning import semantic_map_to_mask_image
from usimgen.methods.common.latent_autoencoder import LatentAutoencoder

SymmetricFlowConfig = SymmFlowMethodConfig | SymmFlowLiteMethodConfig
ModelBuilder = Callable[[int, int], torch.nn.Module]
AutoencoderBuilder = Callable[..., LatentAutoencoder]


@dataclass
class SymmetricFlowAdapter(MethodAdapter):
    """モデル構築だけを注入してSymmFlow系の共通処理を実行する。"""

    config: ExperimentConfig
    execution_context: ExecutionContext
    method_config_type: type[SymmFlowMethodConfig] | type[SymmFlowLiteMethodConfig]
    model_builder: ModelBuilder
    autoencoder_builder: AutoencoderBuilder
    display_name: str
    device: torch.device = field(init=False)
    autoencoder: LatentAutoencoder = field(init=False)
    model: torch.nn.Module = field(init=False)
    image_channels: int = field(default=3, init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    latent_channels: int = field(default=4, init=False)
    freeze_vae: bool = field(default=True, init=False)
    mask_dequantize_beta: float = field(default=15.0, init=False)
    image_weight: float = field(default=0.9, init=False)
    ema_enabled: bool = field(default=False, init=False)
    ema_use_for_infer: bool = field(default=False, init=False)
    training_engine: TrainingEngine = field(init=False)
    flow_path: SymmetricCoupledFlowPath = field(init=False)

    def build_modules(self, context: ExecutionContext) -> None:
        self.execution_context = context
        self.build()

    def _method_config(self) -> SymmetricFlowConfig:
        method = self.config.method
        if not isinstance(method, self.method_config_type):
            raise TypeError(f"{self.display_name}アダプターには対応する設定が必要です")
        return method

    def build(self) -> None:
        self.device = self.execution_context.device
        method = self._method_config()

        self.image_channels = int(self.config.data.image_channels)
        self.ema_enabled = method.ema_enabled
        self.ema_use_for_infer = method.ema_use_for_infer
        self.freeze_vae = method.freeze_vae
        self.mask_dequantize_beta = method.beta
        self.image_weight = method.image_weight

        self.autoencoder = self.autoencoder_builder(
            context=self.execution_context,
            source=method.vae_pretrained_model_name_or_path,
            subfolder=method.vae_subfolder,
            freeze=self.freeze_vae,
            image_channels=self.image_channels,
        )
        frozen_dtype = self.execution_context.autocast_dtype
        if self.freeze_vae and frozen_dtype is not None:
            self.autoencoder.vae.to(dtype=frozen_dtype)
        self.latent_channels = self.autoencoder.latent_channels
        self.flow_path = SymmetricCoupledFlowPath(
            sigma_min=method.sigma_min,
            direction=FORWARD_FLOW,
        )
        self.model = self.model_builder(
            self.latent_channels * 2,
            self.config.data.image_size // 8,
        ).to(self.device)
        self.training_engine = TrainingEngine(
            method=self,
            config=self.config,
            execution_context=self.execution_context,
            ema_module=self.model,
            ema_enabled=self.ema_enabled,
            ema_decay=method.ema_decay,
            ema_use_for_infer=self.ema_use_for_infer,
            module_training_modes={
                self.model: True,
                self.autoencoder: not self.freeze_vae,
            },
        )
        self.optimizer = self.training_engine.optimizer
        self.optimization = self.training_engine.optimization
        self.ema = self.training_engine.ema

    def _encode_mask_latent(self, mask_image: torch.Tensor) -> torch.Tensor:
        noise = (
            self.mask_dequantize_beta
            * (
                torch.rand(
                    mask_image.shape,
                    device=mask_image.device,
                    dtype=mask_image.dtype,
                    generator=self.execution_context.generator,
                )
                - 0.5
            )
            / 127.5
        )
        return self.autoencoder.encode_mode(mask_image + noise)

    def compute_loss(self, batch: Batch) -> LossOutput:
        image = batch["image"]
        semantic_map = batch["semantic_map"]
        if not isinstance(image, torch.Tensor) or not isinstance(semantic_map, torch.Tensor):
            raise TypeError("imageとsemantic_mapはテンソルである必要があります")
        mask_image = semantic_map_to_mask_image(
            semantic_map,
            image_channels=self.image_channels,
        )

        if self.freeze_vae:
            with torch.no_grad():
                image_latent = self.autoencoder.encode_sample(
                    image,
                    generator=self.execution_context.generator,
                )
                mask_latent = self._encode_mask_latent(mask_image)
        else:
            image_latent = self.autoencoder.encode_sample(
                image,
                generator=self.execution_context.generator,
            )
            mask_latent = self._encode_mask_latent(mask_image)

        flow_sample = self.flow_path.sample(
            image_latent=image_latent,
            mask_latent=mask_latent,
            generator=self.execution_context.generator,
        )
        pred_flow = self.model(flow_sample.state, flow_sample.time)
        pred_x = pred_flow[:, : self.latent_channels]
        pred_mask = pred_flow[:, self.latent_channels :]
        target_x = flow_sample.target_velocity[:, : self.latent_channels]
        target_mask = flow_sample.target_velocity[:, self.latent_channels :]
        loss_img = F.mse_loss(pred_x, target_x)
        loss_mask = F.mse_loss(pred_mask, target_mask)
        loss = self.image_weight * loss_img + (1.0 - self.image_weight) * loss_mask
        return LossOutput(
            loss=loss,
            metrics={"loss_img": loss_img, "loss_mask": loss_mask},
        )

    def trainable_parameters(self) -> Iterable[torch.nn.Parameter]:
        yield from self.model.parameters()
        if not self.freeze_vae:
            yield from self.autoencoder.parameters()

    def checkpoint_modules(self) -> Mapping[str, torch.nn.Module]:
        modules: dict[str, torch.nn.Module] = {"model": self.model}
        if not self.freeze_vae:
            modules["autoencoder"] = self.autoencoder
        return modules

    def extra_state_dict(self) -> dict[str, object]:
        return {}

    def load_extra_state_dict(self, state: Mapping[str, object]) -> None:
        if state:
            raise ValueError(f"{self.display_name}は追加状態を持ちません")

    def train_step(self, batch: Batch) -> TrainStepResult:
        return self.training_engine.train_step(batch)

    @torch.inference_mode()
    def validation_step(self, batch: Batch) -> ScalarMetrics:
        return self.training_engine.validation_step(batch)

    def prepare_flow_sampling(
        self,
        batch: Batch,
        *,
        initial_noise: torch.Tensor | None,
    ) -> FlowSamplingPlan:
        semantic_map = batch["semantic_map"].to(self.device)
        mask_image = semantic_map_to_mask_image(
            semantic_map,
            image_channels=self.image_channels,
        )
        with self.execution_context.autocast():
            mask_latent = self._encode_mask_latent(mask_image)
        mask_latent = mask_latent.float()
        batch_size, _, height, width = semantic_map.shape
        image_state = resolve_initial_noise(
            initial_noise,
            shape=(
                batch_size,
                self.latent_channels,
                max(height // 8, 1),
                max(width // 8, 1),
            ),
            device=self.device,
            dtype=torch.float32,
            generator=self.execution_context.generator,
        )
        return FlowSamplingPlan(
            state=torch.cat([image_state, mask_latent], dim=1),
            batch=batch,
            direction=FORWARD_FLOW,
        )

    def predict_for_sampling(
        self,
        state: torch.Tensor,
        time_or_step: float,
        batch: Batch,
    ) -> torch.Tensor:
        del batch
        timesteps = torch.full(
            (state.shape[0],),
            fill_value=time_or_step,
            device=self.device,
            dtype=state.dtype,
        )
        with self.execution_context.autocast():
            velocity = self.model(state, timesteps)
        return velocity.to(dtype=state.dtype)

    def finish_flow_sampling(
        self,
        state: torch.Tensor,
        batch: Batch,
    ) -> dict[str, torch.Tensor]:
        del batch
        with self.execution_context.autocast():
            generated_image = self.autoencoder.decode(state[:, : self.latent_channels])
            generated_image = torch.clamp(generated_image, -1.0, 1.0)
        return {"generated_image": generated_image.detach().float().cpu()}

    @torch.inference_mode()
    def infer(
        self,
        batch: Batch,
        use_ema: bool | None = None,
        *,
        initial_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        self.model.eval()
        self.autoencoder.eval()
        with self.training_engine.ema_scope(use_ema):
            return FlowInferenceEngine().sample(
                self,
                batch,
                initial_noise=initial_noise,
            )
