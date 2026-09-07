from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from usimgen.config.schema import ExperimentConfig, SemFlowMethodConfig
from usimgen.core.execution import ExecutionContext
from usimgen.core.flow import FORWARD_FLOW, REVERSE_FLOW, LinearFlowPath
from usimgen.core.interfaces import (
    Batch,
    LossOutput,
    MethodAdapter,
    ScalarMetrics,
    TrainStepResult,
)
from usimgen.core.registry import register_method
from usimgen.core.training import TrainingEngine
from usimgen.infer.flow import FlowInferenceEngine, FlowSamplingPlan
from usimgen.methods.common.conditioning import semantic_map_to_palette_image
from usimgen.methods.common.latent_autoencoder import (
    LatentAutoencoder,
    build_latent_autoencoder,
)
from usimgen.methods.semflow.model import SemFlowUNet


@dataclass
class SemFlowAdapter(MethodAdapter):
    config: ExperimentConfig
    execution_context: ExecutionContext
    device: torch.device = field(init=False)
    autoencoder: LatentAutoencoder = field(init=False)
    model: SemFlowUNet = field(init=False)
    image_channels: int = field(default=3, init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    latent_channels: int = field(default=4, init=False)
    freeze_vae: bool = field(default=True, init=False)
    ema_enabled: bool = field(default=False, init=False)
    ema_use_for_infer: bool = field(default=False, init=False)
    training_engine: TrainingEngine = field(init=False)
    flow_path: LinearFlowPath = field(init=False)
    semantic_palette_size: int = field(default=6, init=False)
    semantic_palette_step: int = field(default=50, init=False)
    semantic_perturbation_scale: float = field(default=0.1, init=False)

    def build_modules(self, context: ExecutionContext) -> None:
        self.execution_context = context
        self.build()

    def _method_config(self) -> SemFlowMethodConfig:
        method = self.config.method
        if not isinstance(method, SemFlowMethodConfig):
            raise TypeError("SemFlowAdapterにはSemFlow設定が必要です")
        return method

    def build(self) -> None:
        self.device = self.execution_context.device
        method = self._method_config()

        self.image_channels = int(self.config.data.image_channels)
        self.ema_enabled = method.ema_enabled
        self.ema_use_for_infer = method.ema_use_for_infer
        self.freeze_vae = method.freeze_vae
        self.semantic_palette_size = method.semantic_palette_size
        self.semantic_palette_step = method.semantic_palette_step
        self.semantic_perturbation_scale = method.semantic_perturbation_scale

        self.autoencoder = build_latent_autoencoder(
            context=self.execution_context,
            source=method.vae_pretrained_model_name_or_path,
            subfolder=method.vae_subfolder,
            freeze=self.freeze_vae,
            image_channels=self.image_channels,
        )
        self.latent_channels = self.autoencoder.latent_channels
        self.flow_path = LinearFlowPath(direction=FORWARD_FLOW)

        self.model = SemFlowUNet(
            pretrained_model_name_or_path=method.unet_pretrained_model_name_or_path,
            latent_channels=self.latent_channels,
            unet_subfolder=method.unet_subfolder,
            tokenizer_subfolder=method.tokenizer_subfolder,
            text_encoder_subfolder=method.text_encoder_subfolder,
            pretrained_model_revision=method.pretrained_model_revision,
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

    def _semantic_image(self, semantic_map: torch.Tensor) -> torch.Tensor:
        return semantic_map_to_palette_image(
            semantic_map,
            palette_size=self.semantic_palette_size,
            palette_step=self.semantic_palette_step,
        )

    def _perturb_semantic_image(self, semantic_image: torch.Tensor) -> torch.Tensor:
        if self.semantic_perturbation_scale == 0.0:
            return semantic_image
        noise = torch.rand(
            semantic_image.shape,
            device=semantic_image.device,
            dtype=semantic_image.dtype,
            generator=self.execution_context.generator,
        )
        return semantic_image + self.semantic_perturbation_scale * (noise - 0.5)

    def compute_loss(self, batch: Batch) -> LossOutput:
        image = batch["image"]
        semantic_map = batch["semantic_map"]
        if not isinstance(image, torch.Tensor) or not isinstance(semantic_map, torch.Tensor):
            raise TypeError("imageとsemantic_mapはテンソルである必要があります")
        semantic_map = semantic_map.to(self.device)
        semantic_image = self._perturb_semantic_image(self._semantic_image(semantic_map))

        if self.freeze_vae:
            with torch.no_grad():
                z_image = self.autoencoder.encode(
                    image,
                    generator=self.execution_context.generator,
                )
                z_semantic = self.autoencoder.encode_mode(semantic_image)
        else:
            z_image = self.autoencoder.encode(
                image,
                generator=self.execution_context.generator,
            )
            z_semantic = self.autoencoder.encode_mode(semantic_image)

        flow_sample = self.flow_path.sample(
            source=z_image,
            target=z_semantic,
            generator=self.execution_context.generator,
        )
        timestep_index = flow_sample.time * 1000.0
        pred_velocity = self.model(flow_sample.state, timestep_index)
        loss = F.mse_loss(pred_velocity, flow_sample.target_velocity)
        return LossOutput(loss=loss)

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
            raise ValueError("SemFlowは追加状態を持ちません")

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
        if initial_noise is not None:
            raise ValueError("SemFlow はノイズではなくマスク潜在表現を初期状態として使用します")

        semantic_map = batch["semantic_map"].to(self.device)
        semantic_image = self._perturb_semantic_image(self._semantic_image(semantic_map))
        with self.execution_context.autocast():
            source = self.autoencoder.encode_mode(semantic_image)
        prepared_batch = dict(batch)
        prepared_batch["semantic_map"] = semantic_map
        return FlowSamplingPlan(
            state=source.float().clone(),
            batch=prepared_batch,
            direction=REVERSE_FLOW,
        )

    def predict_for_sampling(
        self,
        state: torch.Tensor,
        time_or_step: float,
        batch: Batch,
    ) -> torch.Tensor:
        del batch
        timestep_index = torch.full(
            (state.shape[0],),
            fill_value=int(round(time_or_step * 1000.0)),
            device=self.device,
            dtype=torch.long,
        )
        with self.execution_context.autocast():
            velocity = self.model(state, timestep_index)
        return velocity.to(dtype=state.dtype)

    def finish_flow_sampling(
        self,
        state: torch.Tensor,
        batch: Batch,
    ) -> dict[str, torch.Tensor]:
        del batch
        with self.execution_context.autocast():
            generated_image = self.autoencoder.decode(state).clamp(-1.0, 1.0)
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


def _build_semflow_adapter(
    config: ExperimentConfig,
    execution_context: ExecutionContext,
) -> SemFlowAdapter:
    return SemFlowAdapter(config=config, execution_context=execution_context)


register_method("semflow", _build_semflow_adapter)
