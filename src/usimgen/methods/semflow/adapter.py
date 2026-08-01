from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from usimgen.config.schema import ExperimentConfig, SemFlowMethodConfig
from usimgen.core.execution import ExecutionContext
from usimgen.core.flow import FORWARD_FLOW, LinearFlowPath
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
from usimgen.methods.common.conditioning import semantic_map_to_mask_image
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

        num_classes = self.config.data.num_classes
        self.image_channels = int(self.config.data.image_channels)
        self.ema_enabled = method.ema_enabled
        self.ema_use_for_infer = method.ema_use_for_infer
        self.freeze_vae = method.freeze_vae

        self.autoencoder = build_latent_autoencoder(
            context=self.execution_context,
            source=method.vae_pretrained_model_name_or_path,
            subfolder=method.vae_subfolder,
            freeze=self.freeze_vae,
            image_channels=self.image_channels,
        )
        self.latent_channels = self.autoencoder.latent_channels
        latent_sample_size = self.config.data.image_size // 8
        self.flow_path = LinearFlowPath(direction=FORWARD_FLOW)

        self.model = SemFlowUNet(
            latent_channels=self.latent_channels,
            cond_channels=num_classes,
            model_channels=method.model_channels,
            sample_size=latent_sample_size,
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
                z_target = self.autoencoder.encode(
                    image,
                    generator=self.execution_context.generator,
                )
                z_source = self.autoencoder.encode(
                    mask_image,
                    generator=self.execution_context.generator,
                )
        else:
            z_target = self.autoencoder.encode(
                image,
                generator=self.execution_context.generator,
            )
            z_source = self.autoencoder.encode(
                mask_image,
                generator=self.execution_context.generator,
            )

        flow_sample = self.flow_path.sample(
            source=z_source,
            target=z_target,
            generator=self.execution_context.generator,
        )
        timestep_index = torch.clamp((flow_sample.time * 999.0).long(), min=0, max=999)
        pred_velocity = self.model(flow_sample.state, timestep_index, semantic_map)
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
        mask_image = semantic_map_to_mask_image(
            semantic_map,
            image_channels=self.image_channels,
        )
        with self.execution_context.autocast():
            source = self.autoencoder.encode(
                mask_image,
                generator=self.execution_context.generator,
            )
        prepared_batch = dict(batch)
        prepared_batch["semantic_map"] = semantic_map
        return FlowSamplingPlan(
            state=source.float().clone(),
            batch=prepared_batch,
            direction=FORWARD_FLOW,
        )

    def predict_for_sampling(
        self,
        state: torch.Tensor,
        time_or_step: float,
        batch: Batch,
    ) -> torch.Tensor:
        semantic_map = batch["semantic_map"]
        if not isinstance(semantic_map, torch.Tensor):
            raise TypeError("semantic_mapはテンソルである必要があります")
        timestep_index = torch.full(
            (state.shape[0],),
            fill_value=int(time_or_step * 999),
            device=self.device,
            dtype=torch.long,
        )
        with self.execution_context.autocast():
            velocity = self.model(state, timestep_index, semantic_map)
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
