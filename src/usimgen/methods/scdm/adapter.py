from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler

from usimgen.config.schema import ExperimentConfig, SCDMMethodConfig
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

_DEFAULT_PSIPHI_RESOURCE_ROOT = files("usimgen.assets").joinpath("scdm")


def _load_default_psiphi(dataset_mode: str) -> np.ndarray:
    resource = _DEFAULT_PSIPHI_RESOURCE_ROOT.joinpath(f"{dataset_mode}_psiphi.npy")
    if not resource.is_file():
        raise ValueError(
            "SCDM classwise condition diffusion requires psiphi_path or packaged psiphi file."
        )

    with resource.open("rb") as handle:
        return np.load(handle)


@dataclass
class SCDMAdapter(MethodAdapter):
    config: ExperimentConfig
    execution_context: ExecutionContext
    device: torch.device = field(init=False)
    model: SDMSPADEUNet = field(init=False)
    image_channels: int = field(default=3, init=False)
    noise_scheduler: DDPMScheduler = field(init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    drop_rate: float = field(default=0.0, init=False)
    guidance_scale: float = field(default=1.0, init=False)
    cond_diffuse: bool = field(default=True, init=False)
    cond_opt: str = field(default="discrete_zero_classwise", init=False)
    cond_gammas: torch.Tensor | None = field(default=None, init=False)
    psiphi: torch.Tensor | None = field(default=None, init=False)
    ema_enabled: bool = field(default=False, init=False)
    ema_use_for_infer: bool = field(default=False, init=False)
    training_engine: TrainingEngine = field(init=False)
    diffusion_training: DiffusionTrainingProcess = field(init=False)
    no_instance: bool = field(default=True, init=True)
    method_config: SCDMMethodConfig = field(init=False, repr=False)

    def build_modules(self, context: ExecutionContext) -> None:
        self.execution_context = context
        self.build()

    def build(self) -> None:
        self.device = self.execution_context.device
        method_config = self.config.method
        if not isinstance(method_config, SCDMMethodConfig):
            raise TypeError("SCDMAdapterにはSCDMMethodConfigが必要です")
        self.method_config = method_config

        num_classes = self.config.data.num_classes
        self.image_channels = self.config.data.image_channels
        self.drop_rate = method_config.drop_rate
        self.guidance_scale = method_config.guidance_scale
        self.cond_diffuse = method_config.cond_diffuse
        self.cond_opt = method_config.cond_opt
        self.no_instance = method_config.no_instance
        self.ema_enabled = method_config.ema_enabled
        self.ema_use_for_infer = method_config.ema_use_for_infer

        cond_channels = num_classes if self.no_instance else num_classes + 1

        self.model = SDMSPADEUNet(
            image_channels=self.image_channels,
            cond_channels=cond_channels,
            model_channels=method_config.model_channels,
            image_size=self.config.data.image_size,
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

        if self.cond_diffuse:
            self._prepare_cond_diffusion(num_classes=num_classes)

    def _prepare_cond_diffusion(self, *, num_classes: int) -> None:
        if self.cond_opt == "discrete_zero_uniform":
            timesteps = self.noise_scheduler.config.num_train_timesteps
            cond_betas = torch.linspace(
                float(timesteps),
                1.0,
                timesteps,
                dtype=torch.float32,
                device=self.device,
            )
            cond_betas = 1.0 / cond_betas
            self.cond_gammas = torch.cumprod(1.0 - cond_betas, dim=0)
            return

        if self.cond_opt == "discrete_zero_classwise":
            if self.method_config.psiphi_path is None:
                psiphi = _load_default_psiphi(self.method_config.dataset_mode)
            else:
                psiphi_path = self.method_config.psiphi_path
                if not psiphi_path.is_absolute():
                    psiphi_path = Path.cwd() / psiphi_path
                psiphi = np.load(psiphi_path)

            if psiphi.ndim != 1:
                raise ValueError("psiphi must be 1-D array")
            if len(psiphi) < num_classes:
                raise ValueError("psiphi length must be >= num_classes")

            psiphi = psiphi[:num_classes].astype(np.float32)
            self.psiphi = torch.from_numpy(psiphi).to(self.device)
            return

        raise ValueError(
            "Unsupported cond_opt. Supported: discrete_zero_uniform, discrete_zero_classwise"
        )

    def _build_condition_map(self, batch: Batch) -> torch.Tensor:
        semantic_map = batch["semantic_map"].to(self.device)
        if "mask_index" in batch:
            mask_index = batch["mask_index"].to(self.device).long()
        else:
            mask_index = semantic_map.argmax(dim=1)

        if self.no_instance:
            return semantic_map

        edge_map = extract_mask_edges(mask_index)
        return torch.cat([semantic_map, edge_map], dim=1)

    def _diffuse_condition(
        self, semantic_map: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        if not self.cond_diffuse:
            return semantic_map

        if self.cond_opt == "discrete_zero_uniform":
            if self.cond_gammas is None:
                raise ValueError("cond_gammas is not initialized")
            gamma = self.cond_gammas[timesteps].view(-1, 1, 1, 1)
            noise = torch.rand(
                (semantic_map.shape[0], semantic_map.shape[2], semantic_map.shape[3], 1),
                device=semantic_map.device,
                generator=self.execution_context.generator,
            )
            mask = torch.floor(gamma.permute(0, 2, 3, 1) + noise)
            return semantic_map.permute(0, 2, 3, 1).mul(mask).permute(0, 3, 1, 2)

        if self.cond_opt == "discrete_zero_classwise":
            if self.psiphi is None:
                raise ValueError("psiphi is not initialized")

            bsz = semantic_map.shape[0]
            timestep_ratio = timesteps.float() / float(
                self.noise_scheduler.config.num_train_timesteps
            )
            psiphi = self.psiphi.unsqueeze(0).repeat(bsz, 1)
            log_psiphi = torch.log(psiphi.clamp(min=1e-7))

            numerator = torch.exp(log_psiphi * timestep_ratio.unsqueeze(1)) - 1.0
            denominator = psiphi - 1.0 + 1e-7
            tmp = (numerator / denominator).clamp(max=timestep_ratio.unsqueeze(1))
            tmp = tmp.unsqueeze(1).unsqueeze(2)

            classwise_gamma = 1.0 - (semantic_map.permute(0, 2, 3, 1) * tmp).sum(dim=3)
            noise = torch.rand(
                (semantic_map.shape[0], semantic_map.shape[2], semantic_map.shape[3], 1),
                device=semantic_map.device,
                generator=self.execution_context.generator,
            )
            mask = torch.floor(classwise_gamma.unsqueeze(3) + noise)
            return semantic_map.permute(0, 2, 3, 1).mul(mask).permute(0, 3, 1, 2)

        raise ValueError(
            "Unsupported cond_opt. Supported: discrete_zero_uniform, discrete_zero_classwise"
        )

    def _diffuse_condition_map(
        self,
        cond_map: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        if self.no_instance:
            return self._diffuse_condition(cond_map, timesteps)

        cond_label = cond_map[:, :-1, :, :]
        cond_edge = cond_map[:, -1:, :, :]
        cond_label = self._diffuse_condition(cond_label, timesteps)
        return torch.cat([cond_label, cond_edge], dim=1)

    def compute_loss(self, batch: Batch) -> LossOutput:
        image = batch["image"]
        cond_map = self._build_condition_map(batch)
        if self.model.training:
            cond_map = drop_condition(
                cond_map,
                drop_rate=self.drop_rate,
                generator=self.execution_context.generator,
            )
        diffusion_sample = self.diffusion_training.prepare(image)
        diffused_condition = self._diffuse_condition_map(
            cond_map,
            diffusion_sample.timesteps,
        )
        noise_prediction = self.model(
            diffusion_sample.noisy_state,
            diffusion_sample.timesteps,
            diffused_condition,
        )
        loss = F.mse_loss(noise_prediction, diffusion_sample.target_noise)
        return LossOutput(loss=loss)

    def trainable_parameters(self) -> Iterable[torch.nn.Parameter]:
        return self.model.parameters()

    def checkpoint_modules(self) -> Mapping[str, torch.nn.Module]:
        return {"model": self.model}

    def extra_state_dict(self) -> dict[str, object]:
        return {
            "cond_gammas": (
                self.cond_gammas.detach().cpu() if self.cond_gammas is not None else None
            ),
            "psiphi": self.psiphi.detach().cpu() if self.psiphi is not None else None,
        }

    def load_extra_state_dict(self, state: Mapping[str, object]) -> None:
        self._load_extra_state(state)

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
        diffused_condition = self._diffuse_condition_map(condition_map, timestep_batch)
        conditional_prediction = self.model(state, timestep_batch, diffused_condition)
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
            cond_map = self._build_condition_map(batch)
            sampling_batch: Batch = {
                "condition_map": cond_map,
                "unconditional_condition": torch.zeros_like(cond_map),
            }
            batch_size, _, height, width = cond_map.shape

            infer_config = self.config.infer
            steps = infer_config.num_inference_steps if infer_config is not None else 50
            engine = DiffusionInferenceEngine(
                method_name=self.config.method.name,
                training_scheduler=self.noise_scheduler,
                execution_context=self.execution_context,
            )
            latents = engine.sample(
                self,
                sampling_batch,
                plan=GaussianSamplingPlan(initial_noise=initial_noise),
                shape=(batch_size, self.image_channels, height, width),
                num_inference_steps=steps,
                sampler=infer_config.sampler if infer_config is not None else None,
                solver_order=infer_config.solver_order if infer_config is not None else 2,
                eta=float(infer_config.eta) if infer_config is not None else 0.0,
            )

            return {"generated_image": latents.clamp(-1.0, 1.0).detach().float().cpu()}

    def _load_extra_state(self, state: Mapping[str, object]) -> None:
        if set(state) != {"cond_gammas", "psiphi"}:
            raise ValueError("SCDMのmethod_extra_stateが不正です")
        cond_gammas = state["cond_gammas"]
        psiphi = state["psiphi"]
        if cond_gammas is not None and not isinstance(cond_gammas, torch.Tensor):
            raise ValueError("SCDMのcond_gammasはTensorまたはNoneである必要があります")
        if psiphi is not None and not isinstance(psiphi, torch.Tensor):
            raise ValueError("SCDMのpsiphiはTensorまたはNoneである必要があります")
        if self.cond_diffuse and self.cond_opt == "discrete_zero_uniform":
            if cond_gammas is None or psiphi is not None:
                raise ValueError("SCDMの一様条件拡散状態が不完全です")
        elif self.cond_diffuse and self.cond_opt == "discrete_zero_classwise":
            if psiphi is None or cond_gammas is not None:
                raise ValueError("SCDMのクラス別条件拡散状態が不完全です")
        elif cond_gammas is not None or psiphi is not None:
            raise ValueError("条件拡散が無効なSCDMに追加状態が保存されています")
        self.cond_gammas = (
            cond_gammas.to(self.device) if isinstance(cond_gammas, torch.Tensor) else None
        )
        self.psiphi = psiphi.to(self.device) if isinstance(psiphi, torch.Tensor) else None


def _build_scdm_adapter(
    config: ExperimentConfig,
    execution_context: ExecutionContext,
) -> SCDMAdapter:
    return SCDMAdapter(config=config, execution_context=execution_context)


register_method("scdm", _build_scdm_adapter)
