from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from usimgen.config.schema import ExperimentConfig, SCPDiffMethodConfig
from usimgen.core.ema import ModuleEMA
from usimgen.core.execution import ExecutionContext
from usimgen.core.interfaces import Batch, ScalarMetrics, TrainStepResult
from usimgen.core.registry import register_method
from usimgen.infer.diffusion import (
    DiffusionInferenceEngine,
    GaussianSamplingPlan,
    PreparedSampling,
)
from usimgen.infer.noise import resolve_initial_noise
from usimgen.infer.solvers import DiffusionScheduler
from usimgen.methods.controlnet.adapter import ControlNetAdapter
from usimgen.methods.scp_diff.prior import SCPPriorStatistics, load_scp_prior


@dataclass(frozen=True, slots=True)
class SCPDiffSamplingPlan:
    """SCP-Diffの通常分布または事前分布から拡散初期状態を作る。"""

    adapter: "SCPDiffAdapter"
    initial_noise: torch.Tensor | None

    def prepare(
        self,
        *,
        scheduler: DiffusionScheduler,
        shape: Sequence[int],
        batch: Batch,
        execution_context: ExecutionContext,
    ) -> PreparedSampling:
        if self.adapter.prior_type == "normal":
            self.adapter.actual_prior_timestep = None
            return GaussianSamplingPlan(initial_noise=self.initial_noise).prepare(
                scheduler=scheduler,
                shape=shape,
                batch=batch,
                execution_context=execution_context,
            )

        latent_shape = tuple(shape)
        if len(latent_shape) != 4:
            raise ValueError("SCP-Diffの潜在状態は4次元である必要があります")
        batch_size = latent_shape[0]
        generator = self.adapter._prior_generator()
        prior_x0 = self.adapter._sample_prior_x0(
            batch.get("mask_index"),
            shape=latent_shape,
            dtype=torch.float32,
            generator=generator,
        )
        inference_timesteps, start_timestep = self.adapter._resolve_prior_timesteps(scheduler)
        if self.initial_noise is None:
            diffusion_noise = torch.randn(
                latent_shape,
                generator=generator,
                device=self.adapter.device,
                dtype=torch.float32,
            )
        else:
            diffusion_noise = resolve_initial_noise(
                self.initial_noise,
                shape=latent_shape,
                device=self.adapter.device,
                dtype=torch.float32,
            )
        timestep_batch = start_timestep.to(self.adapter.device).expand(batch_size)
        state = scheduler.add_noise(
            prior_x0,
            diffusion_noise,
            timestep_batch,
        )
        return PreparedSampling(
            state=state,
            timesteps=inference_timesteps,
        )


@dataclass
class SCPDiffAdapter(ControlNetAdapter):
    """学習済みControlNetへ潜在事前分布を適用する推論専用アダプター。"""

    prior_type: str = field(default="normal", init=False)
    prior_diffusion_step: int = field(default=999, init=False)
    prior_statistics: SCPPriorStatistics | None = field(default=None, init=False)
    actual_prior_timestep: int | None = field(default=None, init=False)

    def _method_config(self) -> SCPDiffMethodConfig:
        method = self.config.method
        if not isinstance(method, SCPDiffMethodConfig):
            raise TypeError("SCPDiffAdapterにはSCP-Diff設定が必要です")
        return method

    def build(self) -> None:
        infer_config = self.config.infer
        if infer_config is None:
            raise ValueError("SCP-Diffの構築にはinfer設定が必要です")
        method = self._method_config()

        self.prior_type = method.prior_type
        self.prior_diffusion_step = method.prior_diffusion_step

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
        method = self._method_config()
        self.ema = ModuleEMA(decay=method.ema_decay, enabled=self.ema_enabled)
        self.ema.initialize(self.model.controlnet)

    def _ema_scope(self, use_ema: bool | None):
        apply_ema = self.ema_use_for_infer if use_ema is None else use_ema
        return self.ema.average_parameters(
            self.model.controlnet,
            enabled=apply_ema,
        )

    def _load_prior_statistics(self) -> SCPPriorStatistics:
        infer_config = self.config.infer
        method = self._method_config()
        if infer_config is None or method.prior_stats_path is None:
            raise ValueError("normal以外のprior_typeにはprior_stats_pathが必要です")

        prior_config = self.config.scp_prior
        expected_split = (
            prior_config.split
            if prior_config is not None and prior_config.split is not None
            else self.config.train.train_split
        )
        latent_size = self.config.data.image_size // self.vae_scale_factor
        return load_scp_prior(
            method.prior_stats_path,
            expected_dataset=self.config.data.dataset,
            expected_split=expected_split,
            expected_num_classes=self.config.data.num_classes,
            expected_ignore_index=self.config.data.ignore_index,
            expected_latent_shape=(
                self.latent_channels,
                latent_size,
                latent_size,
            ),
            expected_vae_source=method.vae_pretrained_model_name_or_path,
            expected_vae_subfolder=method.vae_subfolder,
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
        return self.execution_context.generator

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
            ignore_index = self.config.data.ignore_index
            ignored = (
                resized_mask == ignore_index
                if ignore_index is not None
                else torch.zeros_like(resized_mask, dtype=torch.bool)
            )
            invalid_class = ((resized_mask < 0) | (resized_mask >= num_classes)) & ~ignored
            if torch.any(invalid_class):
                invalid_values = torch.unique(resized_mask[invalid_class]).tolist()
                raise ValueError(
                    f"mask_indexに事前統計の対象外クラスが含まれています: {invalid_values}"
                )
            category_index = resized_mask.masked_fill(ignored, 0)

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
            mean = category_mean[category_index]
            variance = category_variance[category_index]

            if self.prior_type == "categorical":
                invalid_category = ~category_valid[category_index] & ~ignored
                if torch.any(invalid_category):
                    invalid_values = torch.unique(category_index[invalid_category]).tolist()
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
                )[row, column, category_index]
                joint_variance = torch.as_tensor(
                    statistics.joint_variance,
                    device=self.device,
                    dtype=dtype,
                )[row, column, category_index]
                joint_valid = torch.as_tensor(
                    statistics.joint_valid,
                    device=self.device,
                    dtype=torch.bool,
                )[row, column, category_index]
                invalid_fallback = ~joint_valid & ~category_valid[category_index] & ~ignored
                if torch.any(invalid_fallback):
                    invalid_values = torch.unique(category_index[invalid_fallback]).tolist()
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

            spatial_mean = torch.as_tensor(
                statistics.spatial_mean,
                device=self.device,
                dtype=dtype,
            ).permute(1, 2, 0)
            spatial_variance = torch.as_tensor(
                statistics.spatial_variance,
                device=self.device,
                dtype=dtype,
            ).permute(1, 2, 0)
            mean = torch.where(ignored.unsqueeze(-1), spatial_mean, mean)
            variance = torch.where(
                ignored.unsqueeze(-1),
                spatial_variance,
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
        eligible_positions = torch.nonzero(
            scheduler.timesteps <= self.prior_diffusion_step,
            as_tuple=False,
        ).flatten()
        if eligible_positions.numel() == 0:
            raise ValueError(
                f"prior_diffusion_step以下の推論時刻を決定できません: {self.prior_diffusion_step}"
            )
        start_timestep = scheduler.timesteps[eligible_positions[0]]
        if hasattr(scheduler, "index_for_timestep"):
            start_index = scheduler.index_for_timestep(start_timestep)
        else:
            start_index = int(eligible_positions[0].item())
        start_timestep = scheduler.timesteps[start_index]
        if hasattr(scheduler, "set_begin_index"):
            scheduler.set_begin_index(start_index)

        self.actual_prior_timestep = int(start_timestep.round().item())
        return (
            scheduler.timesteps[start_index:],
            start_timestep,
        )

    def train_step(self, batch: Batch) -> TrainStepResult:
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

        with self.ema.average_parameters(
            self.model.controlnet,
            enabled=apply_ema,
        ):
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
            engine = DiffusionInferenceEngine(
                method_name=self.config.method.name,
                training_scheduler=self.noise_scheduler,
                execution_context=self.execution_context,
            )
            sampling_batch: Batch = {"semantic_map": semantic_map}
            if "mask_index" in batch:
                sampling_batch["mask_index"] = batch["mask_index"]
            latents = engine.sample(
                self,
                sampling_batch,
                plan=SCPDiffSamplingPlan(
                    adapter=self,
                    initial_noise=initial_noise,
                ),
                shape=latent_shape,
                num_inference_steps=infer_config.num_inference_steps,
                sampler=infer_config.sampler,
                solver_order=infer_config.solver_order,
                eta=float(infer_config.eta),
            )
            with self.execution_context.autocast():
                generated_image = self.autoencoder.decode(latents).clamp(-1.0, 1.0)
            return {"generated_image": generated_image.detach().float().cpu()}

    def checkpoint_method_name(self) -> str:
        return "controlnet"

    def load_checkpoint(
        self,
        checkpoint_path: str,
        *,
        load_training_state: bool = True,
    ) -> None:
        del load_training_state
        super().load_checkpoint(
            checkpoint_path,
            load_training_state=False,
        )

    def save_checkpoint(self, checkpoint_path: str) -> None:
        del checkpoint_path
        raise NotImplementedError("SCP-Diffは推論専用であり、チェックポイントを保存しません")


def _build_scp_diff_adapter(
    config: ExperimentConfig,
    execution_context: ExecutionContext,
) -> SCPDiffAdapter:
    return SCPDiffAdapter(config=config, execution_context=execution_context)


register_method("scp_diff", _build_scp_diff_adapter)
