from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, DDPMScheduler

from usimgen.config.schema import ExperimentConfig
from usimgen.core.interfaces import Batch, MethodAdapter, ScalarMetrics
from usimgen.core.registry import register_method
from usimgen.infer.noise import resolve_initial_noise
from usimgen.infer.solvers import resolve_sampler, run_diffusion_sampling
from usimgen.methods.common.ema import ModuleEMA
from usimgen.methods.common.optimization import TrainOptimizationController
from usimgen.methods.sdm.model import SDMSPADEUNet


@dataclass
class SDMAdapter(MethodAdapter):
    config: ExperimentConfig
    device: torch.device = field(init=False)
    model: SDMSPADEUNet = field(init=False)
    image_channels: int = field(default=3, init=False)
    noise_scheduler: DDPMScheduler = field(init=False)
    ddim_scheduler: DDIMScheduler = field(init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    global_step: int = field(default=0, init=False)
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
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        self.ddim_scheduler = DDIMScheduler(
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
            model=self.model,
            optimizer=self.optimizer,
            train_config=self.config.train,
        )

    def _apply_cond_drop(self, semantic_map: torch.Tensor) -> torch.Tensor:
        if self.drop_rate <= 0.0:
            return semantic_map
        keep_mask = (
            torch.rand((semantic_map.shape[0], 1, 1, 1), device=semantic_map.device)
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

    def train_step(self, batch: Batch) -> ScalarMetrics:
        self.model.train()
        image = batch["image"].to(self.device)
        semantic_map = self._build_condition_map(batch)
        semantic_map = self._apply_cond_drop(semantic_map)

        noise = torch.randn_like(image)
        timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(image.shape[0],),
            device=self.device,
            dtype=torch.long,
        )

        noisy_image = self.noise_scheduler.add_noise(image, noise, timesteps)
        noise_pred = self.model(noisy_image, timesteps, semantic_map)

        loss = F.mse_loss(noise_pred, noise)

        force_step = self.global_step + 1 >= self.config.train.max_steps
        did_step = self.optimization.backward_step(loss, force_step=force_step)
        if did_step:
            self.ema.update(self.model)

        self.global_step += 1
        return {
            "loss": float(loss.detach().cpu().item()),
            "lr": self.optimization.get_lr(),
        }

    @torch.inference_mode()
    def validation_step(self, batch: Batch) -> ScalarMetrics:
        self.model.eval()
        image = batch["image"].to(self.device)
        semantic_map = self._build_condition_map(batch)

        noise = torch.randn_like(image)
        timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(image.shape[0],),
            device=self.device,
            dtype=torch.long,
        )

        noisy_image = self.noise_scheduler.add_noise(image, noise, timesteps)
        noise_pred = self.model(noisy_image, timesteps, semantic_map)
        loss = F.mse_loss(noise_pred, noise)
        return {"loss": float(loss.detach().cpu().item())}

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

            steps = 50
            if self.config.infer is not None:
                steps = self.config.infer.num_inference_steps
            sampler = resolve_sampler(
                self.config.method.name,
                self.config.infer.sampler if self.config.infer is not None else None,
            )

            scheduler = self.noise_scheduler if sampler == "ddpm" else self.ddim_scheduler
            scheduler.set_timesteps(steps)
            latents = resolve_initial_noise(
                initial_noise,
                shape=(batch_size, self.image_channels, height, width),
                device=self.device,
                dtype=semantic_map.dtype,
            )
            eta = 0.0
            if self.config.infer is not None:
                eta = float(self.config.infer.eta)

            def _predict_noise(
                current_latents: torch.Tensor, timestep: torch.Tensor
            ) -> torch.Tensor:
                timestep_batch = timestep.to(self.device).expand(batch_size)
                cond_pred = self.model(current_latents, timestep_batch, semantic_map)
                if self.guidance_scale > 1.0:
                    uncond_pred = self.model(current_latents, timestep_batch, semantic_map_uncond)
                    return uncond_pred + self.guidance_scale * (cond_pred - uncond_pred)
                return cond_pred

            def _step_noise(
                noise_pred: torch.Tensor,
                timestep: torch.Tensor,
                current_latents: torch.Tensor,
            ) -> torch.Tensor:
                if sampler == "ddim":
                    return scheduler.step(
                        noise_pred,
                        timestep,
                        current_latents,
                        eta=eta,
                        use_clipped_model_output=True,
                    ).prev_sample
                return scheduler.step(noise_pred, timestep, current_latents).prev_sample

            latents = run_diffusion_sampling(
                sampler=sampler,
                latents=latents,
                timesteps=scheduler.timesteps,
                predict_noise=_predict_noise,
                step_noise=_step_noise,
            )

            return {"generated_image": latents.clamp(-1.0, 1.0).detach().cpu()}
        finally:
            if apply_ema:
                self.ema.restore(self.model)

    def load_checkpoint(
        self,
        checkpoint_path: str,
        *,
        load_training_state: bool = True,
    ) -> None:
        path = Path(checkpoint_path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["model"])
        if load_training_state:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.optimization.load_state_dict(checkpoint["optimization"])
        self.ema.load_from_checkpoint(
            checkpoint,
            device=self.device if load_training_state else None,
        )
        self.global_step = int(checkpoint.get("global_step", 0))

    def save_checkpoint(self, checkpoint_path: str) -> None:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "optimization": self.optimization.state_dict(),
                "ema": self.ema.to_checkpoint(),
                "global_step": self.global_step,
                "method": self.config.method.name,
            },
            path,
        )


def _build_sdm_adapter(config: ExperimentConfig) -> SDMAdapter:
    return SDMAdapter(config=config)


register_method("sdm", _build_sdm_adapter)
