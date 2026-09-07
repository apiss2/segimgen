from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler

from usimgen.config.schema import (
    ControlNetMethodConfig,
    ExperimentConfig,
    SCPDiffMethodConfig,
)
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
from usimgen.methods.common.latent_autoencoder import (
    LatentAutoencoder,
    build_latent_autoencoder,
)
from usimgen.methods.controlnet.model import MaskOnlyControlNet


@dataclass
class ControlNetAdapter(MethodAdapter):
    config: ExperimentConfig
    execution_context: ExecutionContext
    device: torch.device = field(init=False)
    autoencoder: LatentAutoencoder = field(init=False)
    model: MaskOnlyControlNet = field(init=False)
    image_channels: int = field(default=3, init=False)
    noise_scheduler: DDPMScheduler = field(init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    latent_channels: int = field(default=4, init=False)
    vae_scale_factor: int = field(default=8, init=False)
    freeze_vae: bool = field(default=True, init=False)
    ema_enabled: bool = field(default=False, init=False)
    ema_use_for_infer: bool = field(default=False, init=False)
    training_engine: TrainingEngine = field(init=False)
    diffusion_training: DiffusionTrainingProcess = field(init=False)
    checkpoint_metadata: dict[str, object] = field(init=False)

    def _method_config(self) -> ControlNetMethodConfig | SCPDiffMethodConfig:
        method = self.config.method
        if not isinstance(method, ControlNetMethodConfig | SCPDiffMethodConfig):
            raise TypeError("ControlNetAdapterにはControlNetまたはSCP-Diff設定が必要です")
        return method

    def build_modules(self, context: ExecutionContext) -> None:
        self.execution_context = context
        self.build()

    def build(self) -> None:
        self.device = self.execution_context.device
        method = self._method_config()

        num_classes = self.config.data.num_classes
        self.image_channels = int(self.config.data.image_channels)
        conditioning_scale = method.conditioning_scale
        self.ema_enabled = method.ema_enabled
        self.ema_use_for_infer = method.ema_use_for_infer
        vae_model_id = method.vae_pretrained_model_name_or_path
        vae_subfolder = method.vae_subfolder
        self.freeze_vae = True

        self.autoencoder = build_latent_autoencoder(
            context=self.execution_context,
            source=vae_model_id,
            subfolder=vae_subfolder,
            freeze=True,
            image_channels=self.image_channels,
        )
        self.autoencoder.requires_grad_(False)
        self.autoencoder.eval()
        frozen_dtype = self.execution_context.autocast_dtype
        if frozen_dtype is not None:
            self.autoencoder.vae.to(dtype=frozen_dtype)
        self.latent_channels = self.autoencoder.latent_channels
        self.vae_scale_factor = self.autoencoder.spatial_scale_factor
        if self.config.data.image_size % self.vae_scale_factor != 0:
            raise ValueError(
                "画像解像度はVAEの空間縮小率で割り切れる必要があります: "
                f"image_size={self.config.data.image_size}, "
                f"VAE縮小率={self.vae_scale_factor}"
            )
        latent_sample_size = self.config.data.image_size // self.vae_scale_factor

        self.model = MaskOnlyControlNet(
            base_unet_pretrained_model_name_or_path=method.base_unet_pretrained_model_name_or_path,
            base_unet_subfolder=method.base_unet_subfolder,
            base_unet_revision=method.base_unet_revision,
            base_unet_sample_size_override=method.base_unet_sample_size_override,
            fixed_context_source=method.base_unet_fixed_context_source,
            fixed_context_path=method.base_unet_fixed_context_path,
            context_pretrained_model_name_or_path=(
                method.base_unet_context_pretrained_model_name_or_path
            ),
            tokenizer_subfolder=method.base_unet_tokenizer_subfolder,
            text_encoder_subfolder=method.base_unet_text_encoder_subfolder,
            context_revision=method.base_unet_context_revision,
            latent_channels=self.latent_channels,
            cond_channels=num_classes,
            sample_size=latent_sample_size,
            conditioning_scale=conditioning_scale,
        ).to(self.device)
        if frozen_dtype is not None:
            self.model.base_unet.to(dtype=frozen_dtype)
        if method.trainable_weights_dtype == "fp16":
            if self.execution_context.mixed_precision != "fp16":
                raise ValueError(
                    "ControlNetのtrainable_weights_dtype=fp16にはmixed_precision=fp16が必要です"
                )
            self.model.controlnet.to(dtype=torch.float16)

        noise_schedule = method.noise_schedule
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=method.num_train_timesteps,
            beta_schedule=noise_schedule,
            prediction_type="epsilon",
        )
        self.diffusion_training = DiffusionTrainingProcess(
            scheduler=self.noise_scheduler,
            execution_context=self.execution_context,
        )
        self._build_training_state()
        self.checkpoint_metadata = {
            "base_unet": self.model.base_unet_metadata,
            "vae": {
                "source": self._normalize_source(vae_model_id),
                "subfolder": vae_subfolder,
                "latent_channels": self.latent_channels,
                "scaling_factor": float(self.autoencoder.vae.config.scaling_factor),
                "spatial_scale_factor": self.vae_scale_factor,
            },
            "settings": {
                "image_size": int(self.config.data.image_size),
                "latent_sample_size": latent_sample_size,
                "num_classes": int(num_classes),
                "noise_schedule": noise_schedule,
                "trainable_weights_dtype": method.trainable_weights_dtype,
            },
        }

    def _build_training_state(self) -> None:
        method = self._method_config()
        self.training_engine = TrainingEngine(
            method=self,
            config=self.config,
            execution_context=self.execution_context,
            ema_module=self.model.controlnet,
            ema_enabled=self.ema_enabled,
            ema_decay=method.ema_decay,
            ema_use_for_infer=self.ema_use_for_infer,
            module_training_modes={
                self.model: True,
                self.autoencoder: False,
            },
        )
        self.optimizer = self.training_engine.optimizer
        self.optimization = self.training_engine.optimization
        self.ema = self.training_engine.ema

    @staticmethod
    def _normalize_source(source: str) -> str:
        path = Path(source)
        if path.exists():
            return str(path.resolve())
        return source

    def compute_loss(self, batch: Batch) -> LossOutput:
        image = batch["image"]
        semantic_map = batch["semantic_map"]
        with torch.no_grad():
            latents = self.autoencoder.encode(
                image,
                generator=self.execution_context.generator,
            )
        diffusion_sample = self.diffusion_training.prepare(latents)
        noise_prediction = self.model(
            diffusion_sample.noisy_state,
            diffusion_sample.timesteps,
            semantic_map,
        )
        loss = F.mse_loss(noise_prediction, diffusion_sample.target_noise)
        return LossOutput(loss=loss)

    def trainable_parameters(self) -> Iterable[torch.nn.Parameter]:
        return (
            parameter for parameter in self.model.controlnet.parameters() if parameter.requires_grad
        )

    def checkpoint_modules(self) -> Mapping[str, torch.nn.Module]:
        return {"controlnet": self.model.controlnet}

    def extra_state_dict(self) -> dict[str, object]:
        return {"controlnet_metadata": self.checkpoint_metadata}

    def load_extra_state_dict(self, state: Mapping[str, object]) -> None:
        if set(state) != {"controlnet_metadata"}:
            raise ValueError("ControlNetのmethod_extra_stateが不正です")
        saved_metadata_value = state["controlnet_metadata"]
        if not isinstance(saved_metadata_value, Mapping):
            raise ValueError("ControlNetのcontrolnet_metadataが不正です")
        saved_metadata = dict(saved_metadata_value)
        saved_settings_value = saved_metadata.get("settings")
        if isinstance(saved_settings_value, Mapping):
            saved_metadata["settings"] = {
                key: value
                for key, value in saved_settings_value.items()
                if key != "conditioning_scale"
            }
        if saved_metadata != self.checkpoint_metadata:
            raise ValueError(
                "チェックポイントの基底UNet・固定コンテキスト・VAE・設定識別情報が"
                "現在の構成と一致しません"
            )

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
        semantic_map = batch["semantic_map"]
        timestep_batch = time_or_step.to(self.device).expand(state.shape[0])
        return self.model(state, timestep_batch, semantic_map)

    def _ema_scope(self, use_ema: bool | None):
        return self.training_engine.ema_scope(use_ema)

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
        with self._ema_scope(use_ema):
            semantic_map = batch["semantic_map"].to(self.device)
            batch_size, _, height, width = semantic_map.shape
            if height % self.vae_scale_factor != 0 or width % self.vae_scale_factor != 0:
                raise ValueError("推論入力解像度はVAEの空間縮小率で割り切れる必要があります")
            latent_height = height // self.vae_scale_factor
            latent_width = width // self.vae_scale_factor

            infer_config = self.config.infer
            steps = infer_config.num_inference_steps if infer_config is not None else 50
            engine = DiffusionInferenceEngine(
                method_name=self.config.method.name,
                training_scheduler=self.noise_scheduler,
                execution_context=self.execution_context,
            )
            latents = engine.sample(
                self,
                {"semantic_map": semantic_map},
                plan=GaussianSamplingPlan(initial_noise=initial_noise),
                shape=(batch_size, self.latent_channels, latent_height, latent_width),
                num_inference_steps=steps,
                sampler=infer_config.sampler if infer_config is not None else None,
                solver_order=infer_config.solver_order if infer_config is not None else 2,
                eta=float(infer_config.eta) if infer_config is not None else 0.0,
            )

            with self.execution_context.autocast():
                generated_image = self.autoencoder.decode(latents).clamp(-1.0, 1.0)
            return {"generated_image": generated_image.detach().float().cpu()}

    def checkpoint_model_modules(self) -> Mapping[str, torch.nn.Module]:
        return self.checkpoint_modules()

    def checkpoint_method_extra_state(self) -> dict[str, Any]:
        return self.extra_state_dict()

    def load_checkpoint_method_extra_state(
        self,
        state: Mapping[str, Any],
        *,
        load_training_state: bool,
    ) -> None:
        del load_training_state
        self.load_extra_state_dict(state)


def _build_controlnet_adapter(
    config: ExperimentConfig,
    execution_context: ExecutionContext,
) -> ControlNetAdapter:
    return ControlNetAdapter(config=config, execution_context=execution_context)


register_method("controlnet", _build_controlnet_adapter)
