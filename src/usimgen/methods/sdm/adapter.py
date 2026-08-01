from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler

from usimgen.config.schema import ExperimentConfig, SDMMethodConfig
from usimgen.core.diffusion import DiffusionTrainingProcess
from usimgen.core.execution import ExecutionContext
from usimgen.core.interfaces import (
    Batch,
    LossOutput,
    MethodAdapter,
    ScalarMetrics,
    TrainStepResult,
)
from usimgen.core.registry import register_method
from usimgen.core.training import TrainingEngine
from usimgen.infer.diffusion import DiffusionInferenceEngine, GaussianSamplingPlan
from usimgen.methods.common.conditioning import drop_condition, extract_mask_edges
from usimgen.methods.sdm.model import SDMSPADEUNet


@dataclass
class SDMAdapter(MethodAdapter):
    config: ExperimentConfig
    execution_context: ExecutionContext
    device: torch.device = field(init=False)
    model: SDMSPADEUNet = field(init=False)
    image_channels: int = field(default=3, init=False)
    noise_scheduler: DDPMScheduler = field(init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    drop_rate: float = field(default=0.0, init=False)
    guidance_scale: float = field(default=1.0, init=False)
    ema_enabled: bool = field(default=False, init=False)
    ema_use_for_infer: bool = field(default=False, init=False)
    training_engine: TrainingEngine = field(init=False)
    diffusion_training: DiffusionTrainingProcess = field(init=False)
    no_instance: bool = field(default=True, init=True)

    def build_modules(self, context: ExecutionContext) -> None:
        self.execution_context = context
        self.build()

    def build(self) -> None:
        self.device = self.execution_context.device
        method_config = self.config.method
        if not isinstance(method_config, SDMMethodConfig):
            raise TypeError("SDMAdapterにはSDMMethodConfigが必要です")

        num_classes = self.config.data.num_classes
        self.image_channels = self.config.data.image_channels
        image_size = self.config.data.image_size
        self.drop_rate = method_config.drop_rate
        self.guidance_scale = method_config.guidance_scale
        self.no_instance = method_config.no_instance
        self.ema_enabled = method_config.ema_enabled
        self.ema_use_for_infer = method_config.ema_use_for_infer

        cond_channels = num_classes if self.no_instance else num_classes + 1

        self.model = SDMSPADEUNet(
            image_channels=self.image_channels,
            cond_channels=cond_channels,
            model_channels=method_config.model_channels,
            image_size=image_size,
            num_res_blocks=method_config.num_res_blocks,
            attention_resolutions=method_config.attention_resolutions,
            channel_mult=method_config.channel_mult,
            dropout=method_config.dropout,
            num_heads=method_config.num_heads,
            num_head_channels=-1,
            use_scale_shift_norm=method_config.use_scale_shift_norm,
            resblock_updown=method_config.resblock_updown,
            mid_attention=method_config.mid_attention,
            channels=method_config.channels,
        ).to(self.device)

        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=method_config.num_train_timesteps,
            beta_schedule=method_config.noise_schedule,
            prediction_type="epsilon",
            clip_sample=True,
        )
        self.diffusion_training = DiffusionTrainingProcess(
            scheduler=self.noise_scheduler,
            execution_context=self.execution_context,
        )
        self.training_engine = TrainingEngine(
            method=self,
            config=self.config,
            execution_context=self.execution_context,
            ema_module=self.model,
            ema_enabled=self.ema_enabled,
            ema_decay=method_config.ema_decay,
            ema_use_for_infer=self.ema_use_for_infer,
            module_training_modes={self.model: True},
        )
        self.optimizer = self.training_engine.optimizer
        self.optimization = self.training_engine.optimization
        self.ema = self.training_engine.ema

    def _build_condition_map(self, batch: Batch) -> torch.Tensor:
        semantic_map = batch["semantic_map"].to(self.device)
        if self.no_instance:
            return semantic_map

        if "mask_index" in batch:
            mask_index = batch["mask_index"].to(self.device).long()
        else:
            mask_index = semantic_map.argmax(dim=1)
        edge_map = extract_mask_edges(mask_index)
        return torch.cat([semantic_map, edge_map], dim=1)

    def compute_loss(self, batch: Batch) -> LossOutput:
        image = batch["image"]
        semantic_map = self._build_condition_map(batch)
        if self.model.training:
            semantic_map = drop_condition(
                semantic_map,
                drop_rate=self.drop_rate,
                generator=self.execution_context.generator,
            )
        diffusion_sample = self.diffusion_training.prepare(image)
        noise_prediction = self.model(
            diffusion_sample.noisy_state,
            diffusion_sample.timesteps,
            semantic_map,
        )
        loss = F.mse_loss(noise_prediction, diffusion_sample.target_noise)
        return LossOutput(loss=loss)

    def trainable_parameters(self) -> Iterable[torch.nn.Parameter]:
        return self.model.parameters()

    def checkpoint_modules(self) -> Mapping[str, torch.nn.Module]:
        return {"model": self.model}

    def extra_state_dict(self) -> dict[str, object]:
        return {}

    def load_extra_state_dict(self, state: Mapping[str, object]) -> None:
        if state:
            raise ValueError("SDMは追加状態を持ちません")

    def train_step(self, batch: Batch) -> TrainStepResult:
        return self.training_engine.train_step(batch)

    @torch.inference_mode()
    def validation_step(self, batch: Batch) -> ScalarMetrics:
        return self.training_engine.validation_step(batch)

    @torch.inference_mode()
    def predict_for_sampling(
        self,
        state: torch.Tensor,
        time_or_step: torch.Tensor,
        batch: Batch,
    ) -> torch.Tensor:
        condition_map = batch["condition_map"]
        unconditional_condition = batch["unconditional_condition"]
        timestep_batch = time_or_step.to(self.device).expand(state.shape[0])
        conditional_prediction = self.model(state, timestep_batch, condition_map)
        if self.guidance_scale == 1.0:
            return conditional_prediction
        unconditional_prediction = self.model(
            state,
            timestep_batch,
            unconditional_condition,
        )
        return unconditional_prediction + self.guidance_scale * (
            conditional_prediction - unconditional_prediction
        )

    @torch.inference_mode()
    def infer(
        self,
        batch: Batch,
        use_ema: bool | None = None,
        *,
        initial_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        self.model.eval()
        with self.training_engine.ema_scope(use_ema):
            condition_map = self._build_condition_map(batch)
            sampling_batch: Batch = {
                "condition_map": condition_map,
                "unconditional_condition": torch.zeros_like(condition_map),
            }
            batch_size, _, height, width = condition_map.shape

            infer_config = self.config.infer
            steps = infer_config.num_inference_steps if infer_config is not None else 50
            engine = DiffusionInferenceEngine(
                method_name=self.config.method.name,
                training_scheduler=self.noise_scheduler,
                execution_context=self.execution_context,
            )
            eta = float(infer_config.eta) if infer_config is not None else 0.0

            latents = engine.sample(
                self,
                sampling_batch,
                plan=GaussianSamplingPlan(initial_noise=initial_noise),
                shape=(batch_size, self.image_channels, height, width),
                num_inference_steps=steps,
                sampler=infer_config.sampler if infer_config is not None else None,
                solver_order=infer_config.solver_order if infer_config is not None else 2,
                eta=eta,
            )

            return {"generated_image": latents.clamp(-1.0, 1.0).detach().float().cpu()}


def _build_sdm_adapter(
    config: ExperimentConfig,
    execution_context: ExecutionContext,
) -> SDMAdapter:
    return SDMAdapter(config=config, execution_context=execution_context)


register_method("sdm", _build_sdm_adapter)
