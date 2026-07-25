from dataclasses import dataclass, field
from pathlib import Path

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
from usimgen.methods.common.latent_autoencoder import LatentAutoencoder
from usimgen.methods.common.optimization import TrainOptimizationController
from usimgen.methods.controlnet.model import MaskOnlyControlNet

_SUPPORTED_METHOD_PARAMS = {
    "base_unet_pretrained_model_name_or_path",
    "base_unet_subfolder",
    "base_unet_revision",
    "base_unet_fixed_context_source",
    "base_unet_fixed_context_path",
    "base_unet_context_pretrained_model_name_or_path",
    "base_unet_tokenizer_subfolder",
    "base_unet_text_encoder_subfolder",
    "base_unet_context_revision",
    "conditioning_scale",
    "noise_schedule",
    "vae_pretrained_model_name_or_path",
    "vae_subfolder",
    "freeze_vae",
    "ema_enabled",
    "ema_decay",
    "ema_use_for_infer",
}

_DEPRECATED_METHOD_PARAMS = {
    "guidance_scale": (
        "ControlNet基準実装では使用しません。条件強度にはconditioning_scaleを使用してください。"
    ),
    "model_channels": "事前学習済み基底UNetの構成を使用するため削除してください。",
}


@dataclass
class ControlNetAdapter(MethodAdapter):
    config: ExperimentConfig
    device: torch.device = field(init=False)
    autoencoder: LatentAutoencoder = field(init=False)
    model: MaskOnlyControlNet = field(init=False)
    image_channels: int = field(default=3, init=False)
    noise_scheduler: DDPMScheduler = field(init=False)
    inference_generator: torch.Generator | None = field(init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    global_step: int = field(default=0, init=False)
    latent_channels: int = field(default=4, init=False)
    vae_scale_factor: int = field(default=8, init=False)
    freeze_vae: bool = field(default=True, init=False)
    ema: ModuleEMA = field(init=False)
    ema_enabled: bool = field(default=False, init=False)
    ema_use_for_infer: bool = field(default=False, init=False)
    optimization: TrainOptimizationController = field(init=False)
    checkpoint_metadata: dict[str, object] = field(init=False)

    def build(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._validate_method_params()

        num_classes = self.config.data.num_classes
        self.image_channels = int(self.config.data.image_channels)
        conditioning_scale = float(self.config.method.params.get("conditioning_scale", 1.0))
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
        self.freeze_vae = True

        self.autoencoder = LatentAutoencoder(
            pretrained_model_name_or_path=vae_model_id,
            subfolder=vae_subfolder if vae_subfolder else None,
            freeze=True,
            image_channels=self.image_channels,
        ).to(self.device)
        self.autoencoder.requires_grad_(False)
        self.autoencoder.eval()
        self.latent_channels = self.autoencoder.latent_channels
        self.vae_scale_factor = self._resolve_vae_scale_factor()
        if self.config.data.image_size % self.vae_scale_factor != 0:
            raise ValueError(
                "画像解像度はVAEの空間縮小率で割り切れる必要があります: "
                f"image_size={self.config.data.image_size}, "
                f"VAE縮小率={self.vae_scale_factor}"
            )
        latent_sample_size = self.config.data.image_size // self.vae_scale_factor

        params = self.config.method.params
        base_unet_source = str(params["base_unet_pretrained_model_name_or_path"])
        base_unet_subfolder = self._optional_string_param("base_unet_subfolder")
        base_unet_revision = self._optional_string_param("base_unet_revision")
        fixed_context_source = str(params["base_unet_fixed_context_source"])
        fixed_context_path = self._optional_string_param("base_unet_fixed_context_path")
        context_source = self._optional_string_param(
            "base_unet_context_pretrained_model_name_or_path"
        )
        context_revision = self._optional_string_param("base_unet_context_revision")
        tokenizer_subfolder = str(params.get("base_unet_tokenizer_subfolder", "tokenizer"))
        text_encoder_subfolder = str(params.get("base_unet_text_encoder_subfolder", "text_encoder"))

        self.model = MaskOnlyControlNet(
            base_unet_pretrained_model_name_or_path=base_unet_source,
            base_unet_subfolder=base_unet_subfolder,
            base_unet_revision=base_unet_revision,
            fixed_context_source=fixed_context_source,
            fixed_context_path=fixed_context_path,
            context_pretrained_model_name_or_path=context_source,
            tokenizer_subfolder=tokenizer_subfolder,
            text_encoder_subfolder=text_encoder_subfolder,
            context_revision=context_revision,
            latent_channels=self.latent_channels,
            cond_channels=num_classes,
            sample_size=latent_sample_size,
            conditioning_scale=conditioning_scale,
        ).to(self.device)
        self.ema.initialize(self.model.controlnet)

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
        self._build_training_state()
        self.checkpoint_metadata = {
            "base_unet": self.model.base_unet_metadata,
            "vae": {
                "source": self._normalize_source(vae_model_id),
                "subfolder": vae_subfolder if vae_subfolder else None,
                "latent_channels": self.latent_channels,
                "scaling_factor": float(self.autoencoder.vae.config.scaling_factor),
                "spatial_scale_factor": self.vae_scale_factor,
            },
            "settings": {
                "image_size": int(self.config.data.image_size),
                "latent_sample_size": latent_sample_size,
                "num_classes": int(num_classes),
                "conditioning_scale": conditioning_scale,
                "noise_schedule": noise_schedule,
            },
        }

    def _build_training_state(self) -> None:
        trainable_params = [
            parameter for parameter in self.model.controlnet.parameters() if parameter.requires_grad
        ]
        self.optimizer = torch.optim.AdamW(trainable_params, lr=self.config.train.learning_rate)
        self.optimization = TrainOptimizationController(
            model=self.model.controlnet,
            optimizer=self.optimizer,
            train_config=self.config.train,
        )

    def _validate_method_params(self) -> None:
        params = self.config.method.params
        unsupported = set(params) - _SUPPORTED_METHOD_PARAMS - set(_DEPRECATED_METHOD_PARAMS)
        deprecated = set(params) & set(_DEPRECATED_METHOD_PARAMS)
        messages: list[str] = []

        for key in sorted(deprecated):
            messages.append(f"{key}: {_DEPRECATED_METHOD_PARAMS[key]}")
        if unsupported:
            supported = ", ".join(sorted(_SUPPORTED_METHOD_PARAMS))
            unknown = ", ".join(sorted(unsupported))
            messages.append(f"未対応のmethod.paramsです: {unknown}. 対応キー: {supported}")

        source = params.get("base_unet_pretrained_model_name_or_path")
        if not isinstance(source, str) or not source.strip():
            messages.append("base_unet_pretrained_model_name_or_pathの指定が必要です")
        context_source = params.get("base_unet_fixed_context_source")
        if context_source not in {"stable_diffusion", "artifact", "none"}:
            messages.append(
                "base_unet_fixed_context_sourceにはstable_diffusion、artifact、noneを"
                "指定してください"
            )
        if context_source == "artifact":
            context_path = params.get("base_unet_fixed_context_path")
            if not isinstance(context_path, str) or not context_path.strip():
                messages.append("artifact方式ではbase_unet_fixed_context_pathの指定が必要です")
        if params.get("freeze_vae", True) is not True:
            messages.append("ControlNet基準実装ではfreeze_vae: falseを指定できません")

        if messages:
            raise ValueError("ControlNet method.paramsが不正です。" + " ".join(messages))

    def _optional_string_param(self, name: str) -> str | None:
        value = self.config.method.params.get(name)
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f"{name}は文字列で指定してください")
        return value if value else None

    @staticmethod
    def _normalize_source(source: str) -> str:
        path = Path(source)
        if path.exists():
            return str(path.resolve())
        return source

    def _resolve_vae_scale_factor(self) -> int:
        block_out_channels = getattr(
            self.autoencoder.vae.config,
            "block_out_channels",
            None,
        )
        if not isinstance(block_out_channels, list | tuple) or len(block_out_channels) == 0:
            raise ValueError("VAE configから空間縮小率を取得できません")
        return 2 ** (len(block_out_channels) - 1)

    def train_step(self, batch: Batch) -> ScalarMetrics:
        self.model.train()
        self.autoencoder.eval()
        image = batch["image"].to(self.device)
        semantic_map = batch["semantic_map"].to(self.device)
        with torch.no_grad():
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
            self.ema.update(self.model.controlnet)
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
            self.ema.apply(self.model.controlnet)

        try:
            semantic_map = batch["semantic_map"].to(self.device)
            batch_size, _, height, width = semantic_map.shape
            if height % self.vae_scale_factor != 0 or width % self.vae_scale_factor != 0:
                raise ValueError("推論入力解像度はVAEの空間縮小率で割り切れる必要があります")
            latent_height = height // self.vae_scale_factor
            latent_width = width // self.vae_scale_factor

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
                    shape=(batch_size, self.latent_channels, latent_height, latent_width),
                    device=self.device,
                    dtype=semantic_map.dtype,
                    generator=self.inference_generator,
                )
                * scheduler.init_noise_sigma
            )

            def _predict_noise(
                current_latents: torch.Tensor, timestep: torch.Tensor
            ) -> torch.Tensor:
                timestep_batch = timestep.to(self.device).expand(batch_size)
                return self.model(current_latents, timestep_batch, semantic_map)

            latents = run_diffusion_sampling(
                sampler=sampler,
                scheduler=scheduler,
                latents=latents,
                predict_noise=_predict_noise,
                generator=self.inference_generator,
                eta=float(infer_config.eta) if infer_config is not None else 0.0,
            )

            generated_image = self.autoencoder.decode(latents).clamp(-1.0, 1.0)
            return {"generated_image": generated_image.detach().cpu()}
        finally:
            if apply_ema:
                self.ema.restore(self.model.controlnet)

    def load_checkpoint(
        self,
        checkpoint_path: str,
        *,
        load_training_state: bool = True,
    ) -> None:
        path = Path(checkpoint_path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        checkpoint_metadata = checkpoint.get("metadata")
        if checkpoint_metadata != self.checkpoint_metadata:
            raise ValueError(
                "チェックポイントの基底UNet・固定コンテキスト・VAE・設定識別情報が"
                "現在の構成と一致しません"
            )
        self.model.controlnet.load_state_dict(checkpoint["controlnet"])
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
            "controlnet": self.model.controlnet.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "optimization": self.optimization.state_dict(),
            "ema": self.ema.to_checkpoint(),
            "global_step": self.global_step,
            "method": self.config.method.name,
            "metadata": self.checkpoint_metadata,
        }
        torch.save(checkpoint, path)


def _build_controlnet_adapter(config: ExperimentConfig) -> ControlNetAdapter:
    return ControlNetAdapter(config=config)


register_method("controlnet", _build_controlnet_adapter)
