from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from usimgen.config.schema import ExperimentConfig
from usimgen.core.interfaces import Batch, ScalarMetrics
from usimgen.core.registry import register_method
from usimgen.infer.noise import resolve_initial_noise
from usimgen.infer.solvers import (
    build_diffusion_scheduler,
    resolve_sampler,
    run_diffusion_sampling,
)
from usimgen.methods.controlnet.adapter import ControlNetAdapter
from usimgen.methods.scp_diff.prior import SCPPriorStatistics, load_scp_prior

_SUPPORTED_PRIOR_TYPES = frozenset({"normal", "spatial", "categorical", "spatial_class_joint"})


@dataclass
class SCPDiffAdapter(ControlNetAdapter):
    """学習済みControlNetへ潜在事前分布を適用する推論専用アダプター。"""

    prior_type: str = field(default="normal", init=False)
    prior_diffusion_step: int = field(default=999, init=False)
    prior_statistics: SCPPriorStatistics | None = field(default=None, init=False)
    actual_prior_timestep: int | None = field(default=None, init=False)
    prior_generator: torch.Generator | None = field(default=None, init=False)

    def build(self) -> None:
        infer_config = self.config.infer
        if infer_config is None:
            raise ValueError("SCP-Diffの構築にはinfer設定が必要です")

        self.prior_type = infer_config.prior_type
        if self.prior_type not in _SUPPORTED_PRIOR_TYPES:
            supported = ", ".join(sorted(_SUPPORTED_PRIOR_TYPES))
            raise ValueError(f"未対応のprior_typeです: {self.prior_type}. 対応値: {supported}")
        self.prior_diffusion_step = int(infer_config.prior_diffusion_step)
        if not 0 <= self.prior_diffusion_step < 1000:
            raise ValueError("prior_diffusion_stepは0以上1000未満で指定してください")
        if self.prior_type != "normal" and infer_config.prior_stats_path is None:
            raise ValueError("normal以外のprior_typeにはprior_stats_pathが必要です")

        super().build()
        if self.prior_diffusion_step >= self.noise_scheduler.config.num_train_timesteps:
            raise ValueError(
                "prior_diffusion_stepが学習用ノイズスケジューラの範囲外です: "
                f"{self.prior_diffusion_step} >= "
                f"{self.noise_scheduler.config.num_train_timesteps}"
            )
        if self.prior_type != "normal":
            self.prior_statistics = self._load_prior_statistics()

    def _build_training_state(self) -> None:
        """SCP-Diff固有の学習状態は作成しない。"""

    def _load_prior_statistics(self) -> SCPPriorStatistics:
        infer_config = self.config.infer
        if infer_config is None or infer_config.prior_stats_path is None:
            raise ValueError("normal以外のprior_typeにはprior_stats_pathが必要です")

        prior_config = self.config.scp_prior
        expected_split = (
            prior_config.split
            if prior_config is not None and prior_config.split is not None
            else self.config.train.train_split
        )
        vae_source = str(
            self.config.method.params.get(
                "vae_pretrained_model_name_or_path",
                "stabilityai/sd-vae-ft-mse",
            )
        )
        vae_subfolder_raw = self.config.method.params.get("vae_subfolder")
        vae_subfolder = (
            str(vae_subfolder_raw)
            if isinstance(vae_subfolder_raw, str) and vae_subfolder_raw
            else None
        )
        latent_size = self.config.data.image_size // self.vae_scale_factor
        return load_scp_prior(
            infer_config.prior_stats_path,
            expected_dataset=self.config.data.dataset,
            expected_split=expected_split,
            expected_num_classes=self.config.data.num_classes,
            expected_ignore_index=self.config.data.ignore_index,
            expected_latent_shape=(
                self.latent_channels,
                latent_size,
                latent_size,
            ),
            expected_vae_source=vae_source,
            expected_vae_subfolder=vae_subfolder,
            expected_vae_scaling_factor=float(self.autoencoder.vae.config.scaling_factor),
            expected_controlnet_latent_channels=self.latent_channels,
        )

    @staticmethod
    def _resize_mask_index(
        mask_index: torch.Tensor,
        *,
        target_hw: tuple[int, int],
        batch_size: int,
    ) -> torch.Tensor:
        if mask_index.ndim == 4 and mask_index.shape[1] == 1:
            mask_index = mask_index[:, 0]
        if mask_index.ndim != 3:
            raise ValueError("mask_indexは[B,H,W]または[B,1,H,W]で指定してください")
        if mask_index.shape[0] != batch_size:
            raise ValueError("mask_indexとsemantic_mapのバッチ数が一致しません")
        resized = F.interpolate(
            mask_index.unsqueeze(1).to(dtype=torch.float32),
            size=target_hw,
            mode="nearest",
        )
        return resized[:, 0].to(dtype=torch.long)

    def _prior_generator(self) -> torch.Generator:
        if self.prior_generator is None:
            self.prior_generator = torch.Generator(device=self.device)
            infer_config = self.config.infer
            if infer_config is not None and infer_config.seed is not None:
                self.prior_generator.manual_seed(infer_config.seed)
            else:
                self.prior_generator.seed()
        return self.prior_generator

    def _sample_prior_x0(
        self,
        mask_index: torch.Tensor | None,
        *,
        shape: tuple[int, int, int, int],
        dtype: torch.dtype,
        generator: torch.Generator,
    ) -> torch.Tensor:
        statistics = self.prior_statistics
        if statistics is None:
            raise ValueError("事前分布統計が読み込まれていません")

        batch_size, channels, height, width = shape
        minimum_variance = float(statistics.metadata["minimum_variance"])
        if self.prior_type == "spatial":
            mean = torch.as_tensor(
                statistics.spatial_mean,
                device=self.device,
                dtype=dtype,
            ).unsqueeze(0)
            variance = torch.as_tensor(
                statistics.spatial_variance,
                device=self.device,
                dtype=dtype,
            ).unsqueeze(0)
            mean = mean.expand(batch_size, -1, -1, -1)
            variance = variance.expand(batch_size, -1, -1, -1)
        else:
            if mask_index is None:
                raise ValueError(f"{self.prior_type}事前分布にはmask_indexが必要です")
            resized_mask = self._resize_mask_index(
                mask_index,
                target_hw=(height, width),
                batch_size=batch_size,
            ).to(self.device)
            num_classes = statistics.category_count.shape[0]
            invalid_class = (resized_mask < 0) | (resized_mask >= num_classes)
            if torch.any(invalid_class):
                invalid_values = torch.unique(resized_mask[invalid_class]).tolist()
                raise ValueError(
                    f"mask_indexに事前統計の対象外クラスが含まれています: {invalid_values}"
                )

            category_valid = torch.as_tensor(
                statistics.category_valid,
                device=self.device,
                dtype=torch.bool,
            )
            category_mean = torch.as_tensor(
                statistics.category_mean,
                device=self.device,
                dtype=dtype,
            )
            category_variance = torch.as_tensor(
                statistics.category_variance,
                device=self.device,
                dtype=dtype,
            )
            mean = category_mean[resized_mask]
            variance = category_variance[resized_mask]

            if self.prior_type == "categorical":
                invalid_category = ~category_valid[resized_mask]
                if torch.any(invalid_category):
                    invalid_values = torch.unique(resized_mask[invalid_category]).tolist()
                    raise ValueError(
                        f"有効なカテゴリ事前統計がないクラスが含まれています: {invalid_values}"
                    )
            else:
                row = torch.arange(height, device=self.device).view(1, height, 1)
                column = torch.arange(width, device=self.device).view(1, 1, width)
                joint_mean = torch.as_tensor(
                    statistics.joint_mean,
                    device=self.device,
                    dtype=dtype,
                )[row, column, resized_mask]
                joint_variance = torch.as_tensor(
                    statistics.joint_variance,
                    device=self.device,
                    dtype=dtype,
                )[row, column, resized_mask]
                joint_valid = torch.as_tensor(
                    statistics.joint_valid,
                    device=self.device,
                    dtype=torch.bool,
                )[row, column, resized_mask]
                invalid_fallback = ~joint_valid & ~category_valid[resized_mask]
                if torch.any(invalid_fallback):
                    invalid_values = torch.unique(resized_mask[invalid_fallback]).tolist()
                    raise ValueError(
                        "結合統計の標本数不足時に使用できるカテゴリ事前統計が"
                        f"ありません: {invalid_values}"
                    )
                mean = torch.where(joint_valid.unsqueeze(-1), joint_mean, mean)
                variance = torch.where(
                    joint_valid.unsqueeze(-1),
                    joint_variance,
                    variance,
                )

            mean = mean.permute(0, 3, 1, 2)
            variance = variance.permute(0, 3, 1, 2)

        if tuple(mean.shape) != shape or tuple(variance.shape) != shape:
            raise ValueError(
                "事前分布統計から作成した潜在変数の形状が不正です: "
                f"expected={shape}, mean={tuple(mean.shape)}, "
                f"variance={tuple(variance.shape)}"
            )
        standard_deviation = variance.clamp_min(minimum_variance).sqrt()
        noise = torch.randn(
            shape,
            generator=generator,
            device=self.device,
            dtype=dtype,
        )
        return mean + standard_deviation * noise

    def _resolve_prior_timesteps(
        self,
        scheduler,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eligible = scheduler.timesteps[scheduler.timesteps <= self.prior_diffusion_step]
        if eligible.numel() == 0:
            raise ValueError(
                f"prior_diffusion_step以下の推論時刻を決定できません: {self.prior_diffusion_step}"
            )
        inference_timestep = eligible[0]
        training_timestep = inference_timestep.round().to(dtype=torch.long)
        training_timestep = training_timestep.clamp(
            min=0,
            max=self.noise_scheduler.config.num_train_timesteps - 1,
        )
        self.actual_prior_timestep = int(training_timestep.item())
        return eligible, training_timestep

    def train_step(self, batch: Batch) -> ScalarMetrics:
        del batch
        raise NotImplementedError("SCP-Diffは推論専用であり、学習には対応していません")

    def validation_step(self, batch: Batch) -> ScalarMetrics:
        del batch
        raise NotImplementedError("SCP-Diffは推論専用であり、学習損失を持ちません")

    @torch.inference_mode()
    def infer(
        self,
        batch: Batch,
        use_ema: bool | None = None,
        *,
        initial_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """画像を生成する。

        ``initial_noise`` は ``[B, C_latent, H_latent, W_latent]`` で指定する。
        ``normal`` ではControlNet通常推論の初期標準正規潜在変数を表し、
        それ以外では事前分布から標本化した ``x_0`` を開始時刻へ拡散する
        加法ノイズを表す。
        """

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
            latent_shape = (
                batch_size,
                self.latent_channels,
                latent_height,
                latent_width,
            )

            infer_config = self.config.infer
            if infer_config is None:
                raise ValueError("SCP-Diffの推論にはinfer設定が必要です")
            sampler = resolve_sampler(self.config.method.name, infer_config.sampler)
            scheduler = build_diffusion_scheduler(
                sampler=sampler,
                training_scheduler=self.noise_scheduler,
                solver_order=infer_config.solver_order,
            )
            scheduler.set_timesteps(
                infer_config.num_inference_steps,
                device=self.device,
            )

            if self.prior_type == "normal":
                self.actual_prior_timestep = None
                latents = (
                    resolve_initial_noise(
                        initial_noise,
                        shape=latent_shape,
                        device=self.device,
                        dtype=semantic_map.dtype,
                        generator=self.inference_generator,
                    )
                    * scheduler.init_noise_sigma
                )
                inference_timesteps = scheduler.timesteps
            else:
                generator = self._prior_generator()
                prior_x0 = self._sample_prior_x0(
                    batch.get("mask_index"),
                    shape=latent_shape,
                    dtype=semantic_map.dtype,
                    generator=generator,
                )
                inference_timesteps, actual_timestep = self._resolve_prior_timesteps(scheduler)
                if initial_noise is None:
                    diffusion_noise = torch.randn(
                        latent_shape,
                        generator=generator,
                        device=self.device,
                        dtype=semantic_map.dtype,
                    )
                else:
                    diffusion_noise = resolve_initial_noise(
                        initial_noise,
                        shape=latent_shape,
                        device=self.device,
                        dtype=semantic_map.dtype,
                    )
                timestep_batch = actual_timestep.to(self.device).expand(batch_size)
                latents = self.noise_scheduler.add_noise(
                    prior_x0,
                    diffusion_noise,
                    timestep_batch,
                )

            def _predict_noise(
                current_latents: torch.Tensor,
                timestep: torch.Tensor,
            ) -> torch.Tensor:
                timestep_batch = timestep.to(self.device).expand(batch_size)
                return self.model(current_latents, timestep_batch, semantic_map)

            latents = run_diffusion_sampling(
                sampler=sampler,
                scheduler=scheduler,
                latents=latents,
                predict_noise=_predict_noise,
                generator=self.inference_generator,
                eta=float(infer_config.eta),
                timesteps=inference_timesteps,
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
        del load_training_state
        checkpoint = torch.load(
            Path(checkpoint_path),
            map_location="cpu",
            weights_only=True,
        )
        if checkpoint.get("method") != "controlnet":
            raise ValueError(
                "SCP-Diffと互換性があるのはmethod=controlnetのチェックポイントだけです"
            )
        checkpoint_metadata = checkpoint.get("metadata")
        if checkpoint_metadata != self.checkpoint_metadata:
            raise ValueError(
                "チェックポイントの基底UNet・固定コンテキスト・VAE・設定識別情報が"
                "現在の構成と一致しません"
            )
        self.model.controlnet.load_state_dict(checkpoint["controlnet"])
        self.ema.load_from_checkpoint(checkpoint)
        self.global_step = int(checkpoint.get("global_step", 0))

    def save_checkpoint(self, checkpoint_path: str) -> None:
        del checkpoint_path
        raise NotImplementedError("SCP-Diffは推論専用であり、チェックポイントを保存しません")


def _build_scp_diff_adapter(config: ExperimentConfig) -> SCPDiffAdapter:
    return SCPDiffAdapter(config=config)


register_method("scp_diff", _build_scp_diff_adapter)
