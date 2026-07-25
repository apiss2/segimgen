from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler

from usimgen.config.schema import ExperimentConfig
from usimgen.core.interfaces import Batch, MethodAdapter, ScalarMetrics
from usimgen.core.registry import register_method
from usimgen.infer.noise import resolve_initial_noise
from usimgen.infer.solvers import (
    build_diffusion_scheduler,
    build_inference_generator,
    resolve_sampler,
    run_diffusion_sampling,
)
from usimgen.methods.common.ema import ModuleEMA
from usimgen.methods.common.optimization import TrainOptimizationController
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
    device: torch.device = field(init=False)
    model: SDMSPADEUNet = field(init=False)
    image_channels: int = field(default=3, init=False)
    noise_scheduler: DDPMScheduler = field(init=False)
    inference_generator: torch.Generator | None = field(init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    global_step: int = field(default=0, init=False)
    drop_rate: float = field(default=0.0, init=False)
    guidance_scale: float = field(default=1.0, init=False)
    cond_diffuse: bool = field(default=True, init=False)
    cond_opt: str = field(default="discrete_zero_classwise", init=False)
    cond_gammas: torch.Tensor | None = field(default=None, init=False)
    psiphi: torch.Tensor | None = field(default=None, init=False)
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

    def build(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        num_classes = self.config.data.num_classes
        self.image_channels = int(self.config.data.image_channels)
        model_channels = int(self.config.method.params.get("model_channels", 64))
        num_res_blocks = int(self.config.method.params.get("num_res_blocks", 1))
        mid_attention = bool(self.config.method.params.get("mid_attention", False))
        channels = self._parse_channels(self.config.method.params.get("channels"))
        self.drop_rate = float(self.config.method.params.get("drop_rate", 0.0))
        self.guidance_scale = float(self.config.method.params.get("guidance_scale", 1.0))
        self.cond_diffuse = bool(self.config.method.params.get("cond_diffuse", True))
        self.cond_opt = str(self.config.method.params.get("cond_opt", "discrete_zero_classwise"))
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
            num_res_blocks=num_res_blocks,
            mid_attention=mid_attention,
            channels=channels,
        ).to(self.device)
        self.ema.initialize(self.model)

        noise_schedule = str(self.config.method.params.get("noise_schedule", "linear"))
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=1000,
            beta_schedule=noise_schedule,
            prediction_type="epsilon",
        )
        self.inference_generator = build_inference_generator(
            device=self.device,
            seed=self.config.infer.seed if self.config.infer is not None else None,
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
            psiphi_path_param = self.config.method.params.get("psiphi_path")
            if psiphi_path_param is None:
                dataset_mode = str(self.config.method.params.get("dataset_mode", "ade20k"))
                psiphi = _load_default_psiphi(dataset_mode)
            else:
                psiphi_path = Path(psiphi_path_param)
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
        if "mask_index" in batch:
            mask_index = batch["mask_index"].to(self.device).long()
        else:
            mask_index = semantic_map.argmax(dim=1)

        if self.no_instance:
            return semantic_map

        edge_map = self._compute_edges(mask_index)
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
            denominator = (psiphi - 1.0).clamp(min=1e-7)
            tmp = (numerator / denominator).clamp(max=timestep_ratio.unsqueeze(1))
            tmp = tmp.unsqueeze(1).unsqueeze(2)

            classwise_gamma = 1.0 - (semantic_map.permute(0, 2, 3, 1) * tmp).sum(dim=3)
            noise = torch.rand(
                (semantic_map.shape[0], semantic_map.shape[2], semantic_map.shape[3], 1),
                device=semantic_map.device,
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

    def train_step(self, batch: Batch) -> ScalarMetrics:
        self.model.train()
        image = batch["image"].to(self.device)
        cond_map = self._build_condition_map(batch)
        cond_map = self._apply_cond_drop(cond_map)

        noise = torch.randn_like(image)
        timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(image.shape[0],),
            device=self.device,
            dtype=torch.long,
        )

        noisy_image = self.noise_scheduler.add_noise(image, noise, timesteps)
        cond_t = self._diffuse_condition_map(cond_map, timesteps)
        noise_pred = self.model(noisy_image, timesteps, cond_t)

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
        cond_map = self._build_condition_map(batch)

        noise = torch.randn_like(image)
        timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(image.shape[0],),
            device=self.device,
            dtype=torch.long,
        )

        noisy_image = self.noise_scheduler.add_noise(image, noise, timesteps)
        cond_t = self._diffuse_condition_map(cond_map, timesteps)
        noise_pred = self.model(noisy_image, timesteps, cond_t)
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
            cond_map = self._build_condition_map(batch)
            semantic_map_uncond = torch.zeros_like(cond_map)
            batch_size, _, height, width = cond_map.shape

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
                    dtype=cond_map.dtype,
                    generator=self.inference_generator,
                )
                * scheduler.init_noise_sigma
            )

            def _predict_noise(
                current_latents: torch.Tensor, timestep: torch.Tensor
            ) -> torch.Tensor:
                timestep_batch = timestep.to(self.device).expand(batch_size)
                cond_t = self._diffuse_condition_map(cond_map, timestep_batch)
                cond_pred = self.model(current_latents, timestep_batch, cond_t)

                if self.guidance_scale > 1.0:
                    uncond_pred = self.model(current_latents, timestep_batch, semantic_map_uncond)
                    return uncond_pred + self.guidance_scale * (cond_pred - uncond_pred)
                return cond_pred

            latents = run_diffusion_sampling(
                sampler=sampler,
                scheduler=scheduler,
                latents=latents,
                predict_noise=_predict_noise,
                generator=self.inference_generator,
                eta=float(infer_config.eta) if infer_config is not None else 0.0,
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


def _build_scdm_adapter(config: ExperimentConfig) -> SCDMAdapter:
    return SCDMAdapter(config=config)


register_method("scdm", _build_scdm_adapter)
