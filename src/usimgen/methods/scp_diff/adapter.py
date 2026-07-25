from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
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
from usimgen.methods.scp_diff.model import SCPDiffUNet


@dataclass
class SCPDiffAdapter(MethodAdapter):
    config: ExperimentConfig
    device: torch.device = field(init=False)
    autoencoder: LatentAutoencoder = field(init=False)
    model: SCPDiffUNet = field(init=False)
    image_channels: int = field(default=3, init=False)
    noise_scheduler: DDPMScheduler = field(init=False)
    ddim_scheduler: DDIMScheduler = field(init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    global_step: int = field(default=0, init=False)
    guidance_scale: float = field(default=1.0, init=False)
    prior_spatial_scale: float = field(default=1.0, init=False)
    prior_class_scale: float = field(default=1.0, init=False)
    latent_channels: int = field(default=4, init=False)
    freeze_vae: bool = field(default=True, init=False)
    class_prior_embedding: torch.nn.Parameter = field(init=False)
    prior_type: str = field(default="spatial_class_joint", init=False)
    prior_diffusion_step: int = field(default=999, init=False)
    prior_stats: dict[str, object] = field(default_factory=dict, init=False)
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
        self.prior_spatial_scale = float(
            self.config.method.params.get(
                "prior_spatial_scale",
                self.config.infer.prior_spatial_scale if self.config.infer is not None else 1.0,
            )
        )
        self.prior_class_scale = float(
            self.config.method.params.get(
                "prior_class_scale",
                self.config.infer.prior_class_scale if self.config.infer is not None else 1.0,
            )
        )
        self.prior_type = str(
            self.config.method.params.get(
                "prior_type",
                self.config.infer.prior_type
                if self.config.infer is not None
                else "spatial_class_joint",
            )
        )
        self.prior_diffusion_step = int(
            self.config.method.params.get(
                "prior_diffusion_step",
                self.config.infer.prior_diffusion_step if self.config.infer is not None else 999,
            )
        )

        self.autoencoder = LatentAutoencoder(
            pretrained_model_name_or_path=vae_model_id,
            subfolder=vae_subfolder if vae_subfolder else None,
            freeze=self.freeze_vae,
            image_channels=self.image_channels,
        ).to(self.device)
        self.latent_channels = self.autoencoder.latent_channels
        latent_sample_size = max(self.config.data.image_size // 8, 1)

        self.model = SCPDiffUNet(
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

        self.class_prior_embedding = torch.nn.Parameter(
            torch.randn(num_classes, self.latent_channels, device=self.device) * 0.01
        )
        trainable_params = list(self.model.parameters()) + [self.class_prior_embedding]
        if not self.freeze_vae:
            trainable_params.extend(self.autoencoder.parameters())
        self.optimizer = torch.optim.AdamW(trainable_params, lr=self.config.train.learning_rate)
        self.optimization = TrainOptimizationController(
            model=self.model,
            optimizer=self.optimizer,
            train_config=self.config.train,
        )
        self._load_prior_statistics()

    def _load_prior_statistics(self) -> None:
        stats_path = self.config.method.params.get("prior_stats_path")
        if (
            stats_path is None
            and self.config.infer is not None
            and self.config.infer.prior_stats_path is not None
        ):
            stats_path = self.config.infer.prior_stats_path

        if stats_path is None:
            self.prior_stats = {}
            return

        path = Path(stats_path)
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            self.prior_stats = {}
            return

        loaded = np.load(path, allow_pickle=True)
        if isinstance(loaded, np.ndarray) and loaded.shape == ():
            loaded = loaded.item()
        if isinstance(loaded, dict):
            self.prior_stats = loaded
        else:
            self.prior_stats = {}

    def _sample_spatial_prior(self, semantic_map: torch.Tensor) -> torch.Tensor:
        target_hw = (
            max(semantic_map.shape[2] // 8, 1),
            max(semantic_map.shape[3] // 8, 1),
        )
        if "spatial" in self.prior_stats:
            spatial = self.prior_stats["spatial"]
            mean = torch.tensor(
                spatial["mean"], device=semantic_map.device, dtype=semantic_map.dtype
            )
            std = torch.tensor(spatial["std"], device=semantic_map.device, dtype=semantic_map.dtype)
            noise = torch.randn_like(mean).unsqueeze(0).repeat(semantic_map.shape[0], 1, 1, 1)
            return noise * std + mean

        semantic_map_down = F.interpolate(semantic_map, size=target_hw, mode="nearest")
        spatial_map = semantic_map_down[:, :1, :, :].repeat(1, self.latent_channels, 1, 1)
        return spatial_map * self.prior_spatial_scale

    def _sample_class_prior(self, semantic_map: torch.Tensor) -> torch.Tensor:
        target_hw = (
            max(semantic_map.shape[2] // 8, 1),
            max(semantic_map.shape[3] // 8, 1),
        )
        semantic_map_down = F.interpolate(semantic_map, size=target_hw, mode="nearest")
        class_prior_embedding = self.class_prior_embedding.to(semantic_map.device)
        return torch.einsum("bchw,ck->bkhw", semantic_map_down, class_prior_embedding)

    def _sample_joint_prior(self, semantic_map: torch.Tensor) -> torch.Tensor:
        spatial_prior = self._sample_spatial_prior(semantic_map)
        class_prior = self._sample_class_prior(semantic_map)
        return self.prior_spatial_scale * spatial_prior + self.prior_class_scale * class_prior

    def _build_mask_prior(
        self, semantic_map: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        if self.prior_type in ["normal", "none"]:
            prior_clean = torch.zeros(
                (
                    semantic_map.shape[0],
                    self.latent_channels,
                    max(semantic_map.shape[2] // 8, 1),
                    max(semantic_map.shape[3] // 8, 1),
                ),
                device=semantic_map.device,
                dtype=semantic_map.dtype,
            )
        elif self.prior_type == "spatial":
            prior_clean = self._sample_spatial_prior(semantic_map)
        elif self.prior_type == "class":
            prior_clean = self._sample_class_prior(semantic_map)
        elif self.prior_type in ["spatial_class_joint", "spatial-class-joint", "spatial-class"]:
            prior_clean = self._sample_joint_prior(semantic_map)
        else:
            prior_clean = self._sample_joint_prior(semantic_map)

        prior_step = min(
            max(self.prior_diffusion_step, 0), self.noise_scheduler.config.num_train_timesteps - 1
        )
        prior_t = torch.full_like(timesteps, fill_value=prior_step)
        prior_noise = torch.randn_like(prior_clean)
        prior_noisy = self.noise_scheduler.add_noise(prior_clean, prior_noise, prior_t)
        return prior_noisy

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

        noisy_image = self.noise_scheduler.add_noise(latents, noise, timesteps)
        prior = self._build_mask_prior(semantic_map, timesteps)
        noise_pred = self.model(noisy_image + prior, timesteps, semantic_map)

        loss_eps = F.mse_loss(noise_pred, noise)
        loss_prior = torch.mean(prior.pow(2)) * 0.01
        loss = loss_eps + loss_prior

        force_step = self.global_step + 1 >= self.config.train.max_steps
        did_step = self.optimization.backward_step(loss, force_step=force_step)
        if did_step:
            self.ema.update(self.model)

        self.global_step += 1
        return {
            "loss": float(loss.detach().cpu().item()),
            "loss_eps": float(loss_eps.detach().cpu().item()),
            "loss_prior": float(loss_prior.detach().cpu().item()),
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

        noisy_image = self.noise_scheduler.add_noise(latents, noise, timesteps)
        prior = self._build_mask_prior(semantic_map, timesteps)
        noise_pred = self.model(noisy_image + prior, timesteps, semantic_map)

        loss_eps = F.mse_loss(noise_pred, noise)
        loss_prior = torch.mean(prior.pow(2)) * 0.01
        loss = loss_eps + loss_prior
        return {
            "loss": float(loss.detach().cpu().item()),
            "loss_eps": float(loss_eps.detach().cpu().item()),
            "loss_prior": float(loss_prior.detach().cpu().item()),
        }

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
            init_t = torch.zeros((batch_size,), device=self.device, dtype=torch.long)
            prior = self._build_mask_prior(semantic_map, init_t)
            latents = (
                resolve_initial_noise(
                    initial_noise,
                    shape=(batch_size, self.latent_channels, latent_height, latent_width),
                    device=self.device,
                    dtype=prior.dtype,
                )
                + prior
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
        self.class_prior_embedding.data = checkpoint["class_prior_embedding"].to(self.device)
        self.global_step = int(checkpoint.get("global_step", 0))

    def save_checkpoint(self, checkpoint_path: str) -> None:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "optimization": self.optimization.state_dict(),
            "ema": self.ema.to_checkpoint(),
            "class_prior_embedding": self.class_prior_embedding.detach().cpu(),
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


def _build_scp_diff_adapter(config: ExperimentConfig) -> SCPDiffAdapter:
    return SCPDiffAdapter(config=config)


register_method("scp_diff", _build_scp_diff_adapter)
