from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from usimgen.config.schema import ExperimentConfig
from usimgen.core.interfaces import Batch, MethodAdapter, ScalarMetrics
from usimgen.core.registry import register_method
from usimgen.infer.noise import resolve_initial_noise
from usimgen.infer.solvers import resolve_sampler, run_flow_sampling
from usimgen.methods.common.checkpoint import (
    load_autoencoder_state_if_present,
    save_autoencoder_state_if_trainable,
)
from usimgen.methods.common.ema import ModuleEMA
from usimgen.methods.common.latent_autoencoder import LatentAutoencoder
from usimgen.methods.common.optimization import TrainOptimizationController
from usimgen.methods.symmflow.model import SymmFlowUNet
from usimgen.utils.image_channels import convert_tensor_image_channels

_SUPPORTED_METHOD_PARAMS = {
    "vae_pretrained_model_name_or_path",
    "vae_subfolder",
    "freeze_vae",
    "sigma_min",
    "beta",
    "image_weight",
    "ema_enabled",
    "ema_decay",
    "ema_use_for_infer",
    "unet_config_path",
    "null_embedding_path",
}

_DEPRECATED_METHOD_PARAMS = {
    "model_channels": "SD-UNet config を直接使うため未使用です。削除してください。",
    "symmetry_weight": "現行 SymmFlow では使用しません。削除してください。",
}


@dataclass
class SymmFlowAdapter(MethodAdapter):
    config: ExperimentConfig
    device: torch.device = field(init=False)
    autoencoder: LatentAutoencoder = field(init=False)
    model: SymmFlowUNet = field(init=False)
    image_channels: int = field(default=3, init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    global_step: int = field(default=0, init=False)
    latent_channels: int = field(default=4, init=False)
    freeze_vae: bool = field(default=True, init=False)
    sigma_min: float = field(default=1e-4, init=False)
    mask_dequantize_beta: float = field(default=15.0, init=False)
    image_weight: float = field(default=0.9, init=False)
    ema: ModuleEMA = field(init=False)
    ema_enabled: bool = field(default=False, init=False)
    ema_use_for_infer: bool = field(default=False, init=False)
    optimization: TrainOptimizationController = field(init=False)

    def _semantic_to_mask_image(self, semantic_map: torch.Tensor) -> torch.Tensor:
        if semantic_map.shape[1] <= 1:
            base = semantic_map[:, :1, :, :]
        else:
            class_index = torch.argmax(semantic_map, dim=1, keepdim=True).float()
            denom = float(max(semantic_map.shape[1] - 1, 1))
            base = class_index / denom
        return convert_tensor_image_channels(base * 2.0 - 1.0, self.image_channels)

    def build(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._validate_method_params()

        self.image_channels = int(self.config.data.image_channels)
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
        self.sigma_min = float(self.config.method.params.get("sigma_min", 1e-4))
        self.mask_dequantize_beta = float(self.config.method.params.get("beta", 15.0))
        self.image_weight = float(self.config.method.params.get("image_weight", 0.9))

        self.autoencoder = LatentAutoencoder(
            pretrained_model_name_or_path=vae_model_id,
            subfolder=vae_subfolder if vae_subfolder else None,
            freeze=self.freeze_vae,
            image_channels=self.image_channels,
        ).to(self.device)
        self.latent_channels = self.autoencoder.latent_channels
        latent_sample_size = max(self.config.data.image_size // 8, 1)
        unet_config_path_raw = self.config.method.params.get("unet_config_path")
        unet_config_path = (
            str(unet_config_path_raw) if isinstance(unet_config_path_raw, str) else None
        )
        null_embedding_path_raw = self.config.method.params.get("null_embedding_path")
        null_embedding_path = (
            str(null_embedding_path_raw) if isinstance(null_embedding_path_raw, str) else None
        )

        self.model = SymmFlowUNet(
            state_channels=self.latent_channels * 2,
            sample_size=latent_sample_size,
            unet_config_path=unet_config_path,
            null_embedding_path=null_embedding_path,
        ).to(self.device)
        self.ema.initialize(self.model)

        trainable_params = list(self.model.parameters())
        if not self.freeze_vae:
            trainable_params.extend(self.autoencoder.parameters())

        self.optimizer = torch.optim.AdamW(trainable_params, lr=self.config.train.learning_rate)
        self.optimization = TrainOptimizationController(
            model=self.model,
            optimizer=self.optimizer,
            train_config=self.config.train,
        )

    def _validate_method_params(self) -> None:
        params = self.config.method.params
        unsupported = set(params) - _SUPPORTED_METHOD_PARAMS - set(_DEPRECATED_METHOD_PARAMS)
        deprecated = set(params) & set(_DEPRECATED_METHOD_PARAMS)

        if len(unsupported) == 0 and len(deprecated) == 0:
            return

        messages: list[str] = []
        for key in sorted(deprecated):
            messages.append(f"{key}: {_DEPRECATED_METHOD_PARAMS[key]}")
        if len(unsupported) > 0:
            supported = ", ".join(sorted(_SUPPORTED_METHOD_PARAMS))
            unknown = ", ".join(sorted(unsupported))
            messages.append(f"未対応の method.params です: {unknown}. 対応キー: {supported}")

        raise ValueError("SymmFlow method.params が不正です。" + " ".join(messages))

    def _sample_flow_batch(
        self,
        image_latent: torch.Tensor,
        mask_latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        noise_x = torch.randn_like(image_latent)
        noise_mask = torch.randn_like(mask_latent)

        t = torch.rand((image_latent.shape[0],), device=image_latent.device)
        t_view = t.view(-1, 1, 1, 1)

        x_t = (1.0 - (1.0 - self.sigma_min) * t_view) * noise_x + t_view * image_latent
        mask_t = (1.0 - (1.0 - self.sigma_min) * t_view) * mask_latent + t_view * noise_mask

        optimal_flow_x = image_latent - (1.0 - self.sigma_min) * noise_x
        optimal_flow_mask = noise_mask - (1.0 - self.sigma_min) * mask_latent

        state_t = torch.cat([x_t, mask_t], dim=1)
        target_flow = torch.cat([optimal_flow_x, optimal_flow_mask], dim=1)
        return state_t, target_flow, t

    def _dequantize_mask(self, mask_image: torch.Tensor) -> torch.Tensor:
        noise = self.mask_dequantize_beta * (torch.rand_like(mask_image) - 0.5) / 127.5
        return mask_image + noise

    def _encode_mask_latent(self, mask_image: torch.Tensor) -> torch.Tensor:
        dequantized_mask = self._dequantize_mask(mask_image)
        return self.autoencoder.encode_mode(dequantized_mask)

    def train_step(self, batch: Batch) -> ScalarMetrics:
        self.model.train()
        self.autoencoder.train(not self.freeze_vae)

        image = batch["image"].to(self.device)
        semantic_map = batch["semantic_map"].to(self.device)
        mask_image = self._semantic_to_mask_image(semantic_map)

        if self.freeze_vae:
            with torch.no_grad():
                image_latent = self.autoencoder.encode_sample(image)
                mask_latent = self._encode_mask_latent(mask_image)
        else:
            image_latent = self.autoencoder.encode_sample(image)
            mask_latent = self._encode_mask_latent(mask_image)

        state_t, target_flow, t = self._sample_flow_batch(image_latent, mask_latent)
        pred_flow = self.model(state_t, t)

        pred_x = pred_flow[:, : self.latent_channels]
        pred_m = pred_flow[:, self.latent_channels :]
        target_x = target_flow[:, : self.latent_channels]
        target_m = target_flow[:, self.latent_channels :]

        loss_img = F.mse_loss(pred_x, target_x)
        loss_mask = F.mse_loss(pred_m, target_m)
        loss = self.image_weight * loss_img + (1.0 - self.image_weight) * loss_mask

        force_step = self.global_step + 1 >= self.config.train.max_steps
        did_step = self.optimization.backward_step(loss, force_step=force_step)
        if did_step:
            self.ema.update(self.model)

        self.global_step += 1
        return {
            "loss": float(loss.detach().cpu().item()),
            "loss_img": float(loss_img.detach().cpu().item()),
            "loss_mask": float(loss_mask.detach().cpu().item()),
            "lr": self.optimization.get_lr(),
        }

    @torch.inference_mode()
    def validation_step(self, batch: Batch) -> ScalarMetrics:
        self.model.eval()
        self.autoencoder.eval()

        image = batch["image"].to(self.device)
        semantic_map = batch["semantic_map"].to(self.device)
        mask_image = self._semantic_to_mask_image(semantic_map)

        image_latent = self.autoencoder.encode_sample(image)
        mask_latent = self._encode_mask_latent(mask_image)
        state_t, target_flow, t = self._sample_flow_batch(image_latent, mask_latent)
        pred_flow = self.model(state_t, t)

        pred_x = pred_flow[:, : self.latent_channels]
        pred_m = pred_flow[:, self.latent_channels :]
        target_x = target_flow[:, : self.latent_channels]
        target_m = target_flow[:, self.latent_channels :]

        loss_img = F.mse_loss(pred_x, target_x)
        loss_mask = F.mse_loss(pred_m, target_m)
        loss = self.image_weight * loss_img + (1.0 - self.image_weight) * loss_mask
        return {
            "loss": float(loss.detach().cpu().item()),
            "loss_img": float(loss_img.detach().cpu().item()),
            "loss_mask": float(loss_mask.detach().cpu().item()),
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
            mask_image = self._semantic_to_mask_image(semantic_map)

            mask_latent = self._encode_mask_latent(mask_image)

            batch_size, _, height, width = semantic_map.shape
            latent_height, latent_width = max(height // 8, 1), max(width // 8, 1)

            steps = 20
            if self.config.infer is not None:
                steps = self.config.infer.num_inference_steps
            image_state = resolve_initial_noise(
                initial_noise,
                shape=(batch_size, self.latent_channels, latent_height, latent_width),
                device=self.device,
                dtype=mask_latent.dtype,
            )
            sampler = resolve_sampler(
                self.config.method.name,
                self.config.infer.sampler if self.config.infer is not None else None,
            )

            initial_state = torch.cat([image_state, mask_latent], dim=1)

            def _velocity_fn(current_state: torch.Tensor, t_value: float) -> torch.Tensor:
                timesteps = torch.full(
                    (batch_size,),
                    fill_value=t_value,
                    device=self.device,
                    dtype=current_state.dtype,
                )
                return self.model(current_state, timesteps)

            state = run_flow_sampling(
                sampler=sampler,
                state=initial_state,
                steps=steps,
                velocity_fn=_velocity_fn,
            )

            generated_image = self.autoencoder.decode(state[:, : self.latent_channels])
            generated_image = torch.clamp(generated_image, -1.0, 1.0)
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


def _build_symmflow_adapter(config: ExperimentConfig) -> SymmFlowAdapter:
    return SymmFlowAdapter(config=config)


register_method("symmflow", _build_symmflow_adapter)
