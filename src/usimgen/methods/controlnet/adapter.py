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
from usimgen.methods.common.checkpoint import (
    load_autoencoder_state_if_present,
    save_autoencoder_state_if_trainable,
)
from usimgen.methods.common.ema import ModuleEMA
from usimgen.methods.common.latent_autoencoder import LatentAutoencoder
from usimgen.methods.common.optimization import TrainOptimizationController
from usimgen.methods.controlnet.model import MaskOnlyControlNet


@dataclass
class ControlNetAdapter(MethodAdapter):
    config: ExperimentConfig
    device: torch.device = field(init=False)
    autoencoder: LatentAutoencoder = field(init=False)
    model: MaskOnlyControlNet = field(init=False)
    image_channels: int = field(default=3, init=False)
    noise_scheduler: DDPMScheduler = field(init=False)
    ddim_scheduler: DDIMScheduler = field(init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    global_step: int = field(default=0, init=False)
    guidance_scale: float = field(default=1.0, init=False)
    latent_channels: int = field(default=4, init=False)
    freeze_vae: bool = field(default=True, init=False)
    ema: ModuleEMA = field(init=False)
    ema_enabled: bool = field(default=False, init=False)
    ema_use_for_infer: bool = field(default=False, init=False)
    optimization: TrainOptimizationController = field(init=False)

    def build(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        num_classes = self.config.data.num_classes
        self.image_channels = int(self.config.data.image_channels)
        model_channels = int(self.config.method.params.get("model_channels", 64))
        self.guidance_scale = float(self.config.method.params.get("guidance_scale", 1.0))
        self.ema_enabled = bool(self.config.method.params.get("ema_enabled", False))
        self.ema_use_for_infer = bool(
            self.config.method.params.get("ema_use_for_infer", self.ema_enabled)
        )
        ema_decay = float(self.config.method.params.get("ema_decay", 0.999))
        self.ema = ModuleEMA(decay=ema_decay, enabled=self.ema_enabled)
        vae_model_id = str(
            self.config.method.params.get(
                "vae_pretrained_model_name_or_path",
                "stabilityai/sd-vae-ft-mse",
            )
        )
        vae_subfolder_raw = self.config.method.params.get("vae_subfolder", "")
        vae_subfolder = str(vae_subfolder_raw) if isinstance(vae_subfolder_raw, str) else ""
        self.freeze_vae = bool(self.config.method.params.get("freeze_vae", True))

        self.autoencoder = LatentAutoencoder(
            pretrained_model_name_or_path=vae_model_id,
            subfolder=vae_subfolder if vae_subfolder else None,
            freeze=self.freeze_vae,
            image_channels=self.image_channels,
        ).to(self.device)
        self.latent_channels = self.autoencoder.latent_channels
        latent_sample_size = max(self.config.data.image_size // 8, 1)

        self.model = MaskOnlyControlNet(
            latent_channels=self.latent_channels,
            cond_channels=num_classes,
            model_channels=model_channels,
            sample_size=latent_sample_size,
        ).to(self.device)
        self.ema.initialize(self.model)

        noise_schedule = str(self.config.method.params.get("noise_schedule", "linear"))
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=1000,
            beta_schedule=noise_schedule,
            prediction_type="epsilon",
        )
        self.ddim_scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_schedule=noise_schedule,
            prediction_type="epsilon",
            clip_sample=False,
        )
        trainable_params = list(self.model.parameters())
        if not self.freeze_vae:
            trainable_params.extend(self.autoencoder.parameters())
        self.optimizer = torch.optim.AdamW(trainable_params, lr=self.config.train.learning_rate)
        self.optimization = TrainOptimizationController(
            model=self.model,
            optimizer=self.optimizer,
            train_config=self.config.train,
        )

    def train_step(self, batch: Batch) -> ScalarMetrics:
        self.model.train()
        self.autoencoder.train(not self.freeze_vae)
        image = batch["image"].to(self.device)
        semantic_map = batch["semantic_map"].to(self.device)
        if self.freeze_vae:
            with torch.no_grad():
                latents = self.autoencoder.encode(image)
        else:
            latents = self.autoencoder.encode(image)

        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(latents.shape[0],),
            device=self.device,
            dtype=torch.long,
        )

        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        noise_pred = self.model(noisy_latents, timesteps, semantic_map)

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
        self.autoencoder.eval()
        image = batch["image"].to(self.device)
        semantic_map = batch["semantic_map"].to(self.device)
        latents = self.autoencoder.encode(image)

        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(latents.shape[0],),
            device=self.device,
            dtype=torch.long,
        )

        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        noise_pred = self.model(noisy_latents, timesteps, semantic_map)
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
        self.autoencoder.eval()
        apply_ema = self.ema_use_for_infer if use_ema is None else use_ema
        if apply_ema:
            self.ema.apply(self.model)

        try:
            semantic_map = batch["semantic_map"].to(self.device)
            semantic_map_uncond = torch.zeros_like(semantic_map)
            batch_size, _, height, width = semantic_map.shape
            latent_height, latent_width = max(height // 8, 1), max(width // 8, 1)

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
                shape=(batch_size, self.latent_channels, latent_height, latent_width),
                device=self.device,
                dtype=semantic_map.dtype,
            )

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
                return scheduler.step(noise_pred, timestep, current_latents).prev_sample

            latents = run_diffusion_sampling(
                sampler=sampler,
                latents=latents,
                timesteps=scheduler.timesteps,
                predict_noise=_predict_noise,
                step_noise=_step_noise,
            )

            generated_image = self.autoencoder.decode(latents).clamp(-1.0, 1.0)
            return {"generated_image": generated_image.detach().cpu()}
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
        load_autoencoder_state_if_present(
            checkpoint=checkpoint,
            autoencoder=self.autoencoder,
            freeze_vae=self.freeze_vae,
        )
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
        checkpoint = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "optimization": self.optimization.state_dict(),
            "ema": self.ema.to_checkpoint(),
            "global_step": self.global_step,
            "method": self.config.method.name,
            "freeze_vae": self.freeze_vae,
        }
        save_autoencoder_state_if_trainable(
            checkpoint=checkpoint,
            autoencoder=self.autoencoder,
            freeze_vae=self.freeze_vae,
        )
        torch.save(checkpoint, path)


def _build_controlnet_adapter(config: ExperimentConfig) -> ControlNetAdapter:
    return ControlNetAdapter(config=config)


register_method("controlnet", _build_controlnet_adapter)
