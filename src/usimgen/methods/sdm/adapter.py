from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler

from usimgen.config.schema import ExperimentConfig
from usimgen.core.execution import ExecutionContext
from usimgen.core.interfaces import Batch, MethodAdapter, ScalarMetrics, TrainStepResult
from usimgen.core.registry import register_method
from usimgen.infer.noise import resolve_initial_noise
from usimgen.infer.solvers import (
    build_diffusion_scheduler,
    resolve_sampler,
    run_diffusion_sampling,
)
from usimgen.methods.common.ema import ModuleEMA
from usimgen.methods.common.optimization import TrainOptimizationController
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
    ema: ModuleEMA = field(init=False)
    ema_enabled: bool = field(default=False, init=False)
    ema_use_for_infer: bool = field(default=False, init=False)
    optimization: TrainOptimizationController = field(init=False)
    no_instance: bool = field(default=True, init=True)

    @staticmethod
    def _parse_channels(raw: int | float | str | bool | None) -> tuple[int, ...] | None:
        if raw is None:
            return None
        if isinstance(raw, str):
            values = [part.strip() for part in raw.split(",") if part.strip()]
            if not values:
                raise ValueError("channels must not be empty")
            return tuple(int(part) for part in values)
        raise ValueError("channels must be a comma-separated string")

    @staticmethod
    def _parse_int_tuple(raw: int | float | str | bool | None, name: str) -> tuple[int, ...] | None:
        if raw is None:
            return None
        if isinstance(raw, str):
            values = [part.strip() for part in raw.split(",") if part.strip()]
            if not values:
                raise ValueError(f"{name} must not be empty")
            return tuple(int(part) for part in values)
        raise ValueError(f"{name} must be a comma-separated string")

    def build(self) -> None:
        self.device = self.execution_context.device

        num_classes = self.config.data.num_classes
        self.image_channels = int(self.config.data.image_channels)
        model_channels = int(self.config.method.params.get("model_channels", 64))
        num_res_blocks = int(self.config.method.params.get("num_res_blocks", 1))
        image_size = int(self.config.data.image_size)
        mid_attention = bool(self.config.method.params.get("mid_attention", False))
        channels = self._parse_channels(self.config.method.params.get("channels"))
        channel_mult = self._parse_int_tuple(
            self.config.method.params.get("channel_mult"), "channel_mult"
        )
        attention_resolutions = self._parse_int_tuple(
            self.config.method.params.get("attention_resolutions"),
            "attention_resolutions",
        )
        num_heads = int(self.config.method.params.get("num_heads", 4))
        num_head_channels = int(self.config.method.params.get("num_head_channels", 64))
        resblock_updown = bool(self.config.method.params.get("resblock_updown", True))
        use_scale_shift_norm = bool(self.config.method.params.get("use_scale_shift_norm", True))
        dropout = float(self.config.method.params.get("dropout", 0.0))
        self.drop_rate = float(self.config.method.params.get("drop_rate", 0.0))
        self.guidance_scale = float(self.config.method.params.get("guidance_scale", 1.0))
        self.no_instance = bool(self.config.method.params.get("no_instance", True))
        self.ema_enabled = bool(self.config.method.params.get("ema_enabled", False))
        self.ema_use_for_infer = bool(
            self.config.method.params.get("ema_use_for_infer", self.ema_enabled)
        )
        ema_decay = float(self.config.method.params.get("ema_decay", 0.999))
        self.ema = ModuleEMA(decay=ema_decay, enabled=self.ema_enabled)

        cond_channels = num_classes if self.no_instance else num_classes + 1

        self.model = SDMSPADEUNet(
            image_channels=self.image_channels,
            cond_channels=cond_channels,
            model_channels=model_channels,
            image_size=image_size,
            num_res_blocks=num_res_blocks,
            attention_resolutions=attention_resolutions,
            channel_mult=channel_mult,
            dropout=dropout,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            use_scale_shift_norm=use_scale_shift_norm,
            resblock_updown=resblock_updown,
            mid_attention=mid_attention,
            channels=channels,
        ).to(self.device)
        self.ema.initialize(self.model)

        noise_schedule = str(self.config.method.params.get("noise_schedule", "linear"))
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=1000,
            beta_schedule=noise_schedule,
            prediction_type="epsilon",
            clip_sample=True,
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.train.learning_rate,
        )
        self.optimization = TrainOptimizationController(
            optimizer=self.optimizer,
            train_config=self.config.train,
            execution_context=self.execution_context,
        )

    def _apply_cond_drop(self, semantic_map: torch.Tensor) -> torch.Tensor:
        if self.drop_rate <= 0.0:
            return semantic_map
        keep_mask = (
            torch.rand(
                (semantic_map.shape[0], 1, 1, 1),
                device=semantic_map.device,
                generator=self.execution_context.generator,
            )
            > self.drop_rate
        ).float()
        return semantic_map * keep_mask

    @staticmethod
    def _compute_edges(mask_index: torch.Tensor) -> torch.Tensor:
        if mask_index.ndim != 3:
            raise ValueError("mask_index must be BxHxW tensor")

        edge = torch.zeros_like(mask_index, dtype=torch.bool)
        edge[:, :, 1:] |= mask_index[:, :, 1:] != mask_index[:, :, :-1]
        edge[:, :, :-1] |= mask_index[:, :, 1:] != mask_index[:, :, :-1]
        edge[:, 1:, :] |= mask_index[:, 1:, :] != mask_index[:, :-1, :]
        edge[:, :-1, :] |= mask_index[:, 1:, :] != mask_index[:, :-1, :]
        return edge.float().unsqueeze(1)

    def _build_condition_map(self, batch: Batch) -> torch.Tensor:
        semantic_map = batch["semantic_map"].to(self.device)
        if self.no_instance:
            return semantic_map

        if "mask_index" in batch:
            mask_index = batch["mask_index"].to(self.device).long()
        else:
            mask_index = semantic_map.argmax(dim=1)
        edge_map = self._compute_edges(mask_index)
        return torch.cat([semantic_map, edge_map], dim=1)

    def train_step(self, batch: Batch) -> TrainStepResult:
        self.model.train()
        image = batch["image"].to(self.device)
        semantic_map = self._build_condition_map(batch)
        semantic_map = self._apply_cond_drop(semantic_map)

        noise = torch.randn(
            image.shape,
            device=image.device,
            dtype=image.dtype,
            generator=self.execution_context.generator,
        )
        timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(image.shape[0],),
            device=self.device,
            dtype=torch.long,
            generator=self.execution_context.generator,
        )

        with self.execution_context.autocast():
            noisy_image = self.noise_scheduler.add_noise(image, noise, timesteps)
            noise_pred = self.model(noisy_image, timesteps, semantic_map)
            loss = F.mse_loss(noise_pred, noise)

        result = self.optimization.backward_step(
            loss,
            metrics={"loss": self.execution_context.metric_value(loss)},
            sample_count=int(image.shape[0]),
        )
        if result.did_optimizer_step:
            self.ema.update(self.model)
        return result

    @torch.inference_mode()
    def validation_step(self, batch: Batch) -> ScalarMetrics:
        self.model.eval()
        image = batch["image"].to(self.device)
        semantic_map = self._build_condition_map(batch)

        noise = torch.randn(
            image.shape,
            device=image.device,
            dtype=image.dtype,
            generator=self.execution_context.generator,
        )
        timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(image.shape[0],),
            device=self.device,
            dtype=torch.long,
            generator=self.execution_context.generator,
        )

        with self.execution_context.autocast():
            noisy_image = self.noise_scheduler.add_noise(image, noise, timesteps)
            noise_pred = self.model(noisy_image, timesteps, semantic_map)
            loss = F.mse_loss(noise_pred, noise)
        return {"loss": self.execution_context.metric_value(loss)}

    @torch.inference_mode()
    def infer(
        self,
        batch: Batch,
        use_ema: bool | None = None,
        *,
        initial_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        self.model.eval()
        apply_ema = self.ema_use_for_infer if use_ema is None else use_ema
        if apply_ema:
            self.ema.apply(self.model)

        try:
            semantic_map = self._build_condition_map(batch)
            semantic_map_uncond = torch.zeros_like(semantic_map)
            batch_size, _, height, width = semantic_map.shape

            infer_config = self.config.infer
            steps = infer_config.num_inference_steps if infer_config is not None else 50
            sampler = resolve_sampler(
                self.config.method.name,
                infer_config.sampler if infer_config is not None else None,
            )

            scheduler = build_diffusion_scheduler(
                sampler=sampler,
                training_scheduler=self.noise_scheduler,
                solver_order=infer_config.solver_order if infer_config is not None else 2,
            )
            scheduler.set_timesteps(steps, device=self.device)
            latents = (
                resolve_initial_noise(
                    initial_noise,
                    shape=(batch_size, self.image_channels, height, width),
                    device=self.device,
                    dtype=torch.float32,
                    generator=self.execution_context.generator,
                )
                * scheduler.init_noise_sigma
            )
            eta = float(infer_config.eta) if infer_config is not None else 0.0

            def _predict_noise(
                current_latents: torch.Tensor, timestep: torch.Tensor
            ) -> torch.Tensor:
                timestep_batch = timestep.to(self.device).expand(batch_size)
                with self.execution_context.autocast():
                    cond_pred = self.model(current_latents, timestep_batch, semantic_map)
                    if self.guidance_scale > 1.0:
                        uncond_pred = self.model(
                            current_latents,
                            timestep_batch,
                            semantic_map_uncond,
                        )
                        prediction = uncond_pred + self.guidance_scale * (cond_pred - uncond_pred)
                    else:
                        prediction = cond_pred
                return prediction.to(dtype=current_latents.dtype)

            latents = run_diffusion_sampling(
                sampler=sampler,
                scheduler=scheduler,
                latents=latents,
                predict_noise=_predict_noise,
                generator=self.execution_context.generator,
                eta=eta,
            )

            return {"generated_image": latents.clamp(-1.0, 1.0).detach().float().cpu()}
        finally:
            if apply_ema:
                self.ema.restore(self.model)


def _build_sdm_adapter(
    config: ExperimentConfig,
    execution_context: ExecutionContext,
) -> SDMAdapter:
    return SDMAdapter(config=config, execution_context=execution_context)


register_method("sdm", _build_sdm_adapter)
