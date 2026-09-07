from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NoiseSchedule = Literal["linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid"]
Sampler = Literal[
    "ddpm",
    "ddim",
    "euler_discrete",
    "heun_discrete",
    "dpmpp_2m",
    "euler",
    "heun",
]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
PositiveFloat = Annotated[float, Field(strict=True, gt=0.0)]
Probability = Annotated[float, Field(strict=True, ge=0.0, le=1.0)]


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(ConfigModel):
    dataset: Literal["standard_pairs", "cityscapes"] = "standard_pairs"
    root_dir: Path
    image_size: PositiveInt = 256
    image_channels: Literal[1, 3] = 3
    num_classes: PositiveInt = 19
    ignore_index: int | None = 255
    batch_size: PositiveInt = 4
    num_workers: NonNegativeInt = 4
    max_samples: PositiveInt | None = None
    image_dirname: str = "images"
    mask_dirname: str = "masks"
    image_suffix: str = ""
    mask_suffix: str = ""
    mask_file_extension: str = ".png"
    image_extensions: list[str] = Field(default_factory=lambda: [".png", ".jpg", ".jpeg"])
    augment_enabled: bool = False
    augment_hflip_prob: Probability = 0.0
    augment_color_jitter: Probability = 0.0
    augment_random_resized_crop: bool = False
    augment_crop_min_scale: Probability = 0.8
    augment_crop_max_scale: Probability = 1.0

    @model_validator(mode="after")
    def validate_crop_scale(self) -> "DataConfig":
        if self.augment_crop_min_scale > self.augment_crop_max_scale:
            raise ValueError("augment_crop_min_scaleはaugment_crop_max_scale以下にしてください")
        return self


class CardiacUDAConfig(ConfigModel):
    """CardiacUDAの変換、連続フレーム生成、評価に共通する設定。"""

    source_root: Path
    prepared_root: Path = Path("datasets/cardiacUDC_prepared_256")
    metadata_filename: str = "metadata.jsonl"
    seven_zip_executable: str = "7z"
    min_mask_pixels: NonNegativeInt = 1
    skip_invalid: bool = False
    max_volumes: PositiveInt | None = None
    group_splits: dict[str, Literal["train", "val", "test", "exclude"]] = Field(
        default_factory=dict
    )
    sequence_split: str = "val"
    sequence_length: PositiveInt = 16
    frame_stride: PositiveInt = 1
    sequence_output_dir: Path = Path("outputs/cardiacudc/sequence")
    fps: PositiveFloat = 10.0
    seed: int = 42


class TrainConfig(ConfigModel):
    output_dir: Path = Path("outputs/sdm")
    resume_checkpoint_path: Path | None = None
    checkpoint_policy: Literal["all", "latest_only", "latest+best"] = "all"
    mixed_precision: Literal["no", "fp16", "bf16"] = "no"
    seed: int = 42
    max_steps: PositiveInt = 2000
    log_every: PositiveInt = 20
    save_every: PositiveInt = 500
    learning_rate: PositiveFloat = 1e-4
    optimizer: Literal["adamw", "adafactor"] = "adamw"
    optimizer_foreach: bool | None = None
    train_split: str = "train"
    gradient_accumulation_steps: PositiveInt = 1
    max_grad_norm: PositiveFloat | None = None
    lr_scheduler: Literal["constant", "warmup_cosine", "OneCycleLR"] = "constant"
    lr_warmup_steps: NonNegativeInt = 0
    deterministic: bool = False
    tensorboard_enabled: bool = True
    preview_enabled: bool = True
    preview_use_ema: bool = False
    preview_num_samples: PositiveInt = 4
    preview_seed: int = 123
    preview_split: str = "val"
    validation_every: NonNegativeInt = 0
    validation_split: str = "val"
    validation_seed: int = 321
    validation_batch_size: PositiveInt = 4
    validation_num_loss_batches: PositiveInt = 4
    validation_num_samples: PositiveInt = 16
    validation_metrics: list[Literal["fid", "lpips", "clip_similarity"]] = Field(
        default_factory=lambda: ["fid", "clip_similarity"]
    )
    validation_use_ema: bool = True
    validation_clip_model_name_or_path: str = "openai/clip-vit-base-patch32"
    best_checkpoint_metric: Literal["loss", "fid", "lpips", "clip_similarity"] = "loss"
    best_checkpoint_mode: Literal["auto", "min", "max"] = "auto"


class InferConfig(ConfigModel):
    checkpoint_path: Path
    output_dir: Path = Path("outputs/infer")
    overwrite_output: bool = False
    use_ema: bool = True
    seed: int | None = None
    num_inference_steps: PositiveInt = 50
    sampler: Sampler | None = None
    solver_order: Annotated[int, Field(strict=True, ge=1, le=3)] = 2
    eta: Annotated[float, Field(strict=True, ge=0.0)] = 0.0
    split: str = "val"
    num_samples: PositiveInt = 8
    batch_size: PositiveInt = 1

    @model_validator(mode="after")
    def validate_sampler_options(self) -> "InferConfig":
        if self.eta != 0.0 and self.sampler != "ddim":
            raise ValueError("etaはDDIMサンプラーでのみ0以外を指定できます")
        if self.solver_order != 2 and self.sampler != "dpmpp_2m":
            raise ValueError("既定値以外のsolver_orderはDPM-Solver++サンプラーでのみ指定できます")
        return self


class SCPPriorPreparationConfig(ConfigModel):
    output_path: Path
    split: str | None = None
    minimum_sample_count: PositiveInt = 1
    minimum_variance: Annotated[float, Field(strict=True, ge=0.0)] = 1e-6
    batch_size: PositiveInt | None = None
    disable_augmentation: bool = True
    overwrite: bool = False


class EMAMethodConfig(ConfigModel):
    ema_enabled: bool = False
    ema_decay: Annotated[float, Field(strict=True, gt=0.0, le=1.0)] = 0.999
    ema_use_for_infer: bool = False


class DiffusionMethodConfig(EMAMethodConfig):
    noise_schedule: NoiseSchedule = "linear"
    num_train_timesteps: PositiveInt = 1000


class SPADEMethodConfig(DiffusionMethodConfig):
    model_channels: PositiveInt = 64
    num_res_blocks: PositiveInt = 1
    mid_attention: bool = False
    channels: tuple[PositiveInt, ...] | None = None
    channel_mult: tuple[PositiveInt, ...] | None = None
    attention_resolutions: tuple[PositiveInt, ...] | None = None
    num_heads: PositiveInt = 4
    resblock_updown: bool = True
    use_scale_shift_norm: bool = True
    dropout: Probability = 0.0
    drop_rate: Probability = 0.0
    guidance_scale: Annotated[float, Field(strict=True, ge=0.0)] = 1.0
    no_instance: bool = True

    @model_validator(mode="after")
    def validate_channel_definition(self) -> "SPADEMethodConfig":
        if self.guidance_scale != 1.0 and not 0.0 < self.drop_rate < 1.0:
            raise ValueError("guidance_scaleが1.0以外の場合は0 < drop_rate < 1が必要です")
        if self.channels is not None and self.channel_mult is not None:
            raise ValueError("channelsとchannel_multは同時に指定できません")
        if self.channels is not None:
            if len(self.channels) < 2:
                raise ValueError("channelsには2段以上を指定してください")
            base_channels = self.channels[0]
            if any(channels % base_channels != 0 for channels in self.channels):
                raise ValueError("channelsの各要素は先頭要素の整数倍にしてください")
            if "model_channels" in self.model_fields_set and self.model_channels != base_channels:
                raise ValueError("channels指定時のmodel_channelsはchannels[0]と一致させてください")
        if self.channel_mult is not None and len(self.channel_mult) < 2:
            raise ValueError("channel_multには2段以上を指定してください")
        return self

    def effective_channels(self) -> tuple[int, ...] | None:
        if self.channels is not None:
            return tuple(self.channels)
        if self.channel_mult is None:
            return None
        return tuple(self.model_channels * multiplier for multiplier in self.channel_mult)


class SDMMethodConfig(SPADEMethodConfig):
    name: Literal["sdm"] = "sdm"


class SCDMMethodConfig(SPADEMethodConfig):
    name: Literal["scdm"] = "scdm"
    cond_diffuse: bool = True
    cond_opt: Literal["discrete_zero_uniform", "discrete_zero_classwise"] = (
        "discrete_zero_classwise"
    )
    psiphi_path: Path | None = None
    dataset_mode: Literal["ade20k", "celeba", "coco"] = "ade20k"

    @model_validator(mode="after")
    def validate_condition_diffusion(self) -> "SCDMMethodConfig":
        condition_fields = {"cond_opt", "psiphi_path", "dataset_mode"}
        if not self.cond_diffuse and self.model_fields_set & condition_fields:
            raise ValueError("cond_diffuseがfalseの場合は条件拡散項目を指定できません")
        if self.cond_opt == "discrete_zero_uniform":
            invalid = self.model_fields_set & {"psiphi_path", "dataset_mode"}
            if invalid:
                raise ValueError(
                    "discrete_zero_uniformではpsiphi_pathとdataset_modeを指定できません"
                )
        return self


class ControlNetMethodConfig(DiffusionMethodConfig):
    name: Literal["controlnet"] = "controlnet"
    base_unet_pretrained_model_name_or_path: str
    base_unet_subfolder: str | None = None
    base_unet_revision: str | None = None
    base_unet_sample_size_override: PositiveInt | None = None
    base_unet_fixed_context_source: Literal["stable_diffusion", "artifact", "none"]
    base_unet_fixed_context_path: Path | None = None
    base_unet_context_pretrained_model_name_or_path: str | None = None
    base_unet_tokenizer_subfolder: str = "tokenizer"
    base_unet_text_encoder_subfolder: str = "text_encoder"
    base_unet_context_revision: str | None = None
    trainable_weights_dtype: Literal["fp32", "fp16"] = "fp32"
    conditioning_scale: Annotated[float, Field(strict=True, ge=0.0)] = 1.0
    vae_pretrained_model_name_or_path: str = "stabilityai/sd-vae-ft-mse"
    vae_subfolder: str | None = None
    freeze_vae: Literal[True] = True

    @model_validator(mode="after")
    def validate_sources(self) -> "ControlNetMethodConfig":
        if not self.base_unet_pretrained_model_name_or_path.strip():
            raise ValueError("base_unet_pretrained_model_name_or_pathは空にできません")
        if not self.vae_pretrained_model_name_or_path.strip():
            raise ValueError("vae_pretrained_model_name_or_pathは空にできません")
        if self.base_unet_fixed_context_source == "artifact":
            if self.base_unet_fixed_context_path is None:
                raise ValueError("artifact方式ではbase_unet_fixed_context_pathが必要です")
        elif self.base_unet_fixed_context_path is not None:
            raise ValueError("base_unet_fixed_context_pathはartifact方式でのみ指定できます")
        return self


class SCPDiffMethodConfig(ControlNetMethodConfig):
    name: Literal["scp_diff"] = "scp_diff"
    prior_type: Literal["normal", "spatial", "categorical", "spatial_class_joint"] = "normal"
    prior_stats_path: Path | None = None
    prior_diffusion_step: NonNegativeInt = 999

    @model_validator(mode="after")
    def validate_prior(self) -> "SCPDiffMethodConfig":
        if self.prior_type != "normal" and self.prior_stats_path is None:
            raise ValueError("normal以外のprior_typeにはprior_stats_pathが必要です")
        if self.prior_diffusion_step >= self.num_train_timesteps:
            raise ValueError("prior_diffusion_stepは学習スケジューラの範囲内にしてください")
        return self


class VAEMethodConfig(EMAMethodConfig):
    vae_pretrained_model_name_or_path: str = "stabilityai/sd-vae-ft-mse"
    vae_subfolder: str | None = None
    freeze_vae: bool = True


class SemFlowMethodConfig(VAEMethodConfig):
    name: Literal["semflow"] = "semflow"
    model_channels: PositiveInt = 64


class SymmFlowMethodConfig(VAEMethodConfig):
    name: Literal["symmflow"] = "symmflow"
    sigma_min: Annotated[float, Field(strict=True, gt=0.0, le=1.0)] = 1e-4
    beta: PositiveFloat = 15.0
    image_weight: Probability = 0.9
    unet_config_path: Path | None = None
    null_embedding_path: Path | None = None


class SymmFlowLiteMethodConfig(VAEMethodConfig):
    name: Literal["symmflow_lite"] = "symmflow_lite"
    sigma_min: Annotated[float, Field(strict=True, gt=0.0, le=1.0)] = 1e-4
    beta: PositiveFloat = 15.0
    image_weight: Probability = 0.9
    unet_config_path: Path | None = None


MethodConfig = Annotated[
    SDMMethodConfig
    | SCDMMethodConfig
    | ControlNetMethodConfig
    | SCPDiffMethodConfig
    | SemFlowMethodConfig
    | SymmFlowMethodConfig
    | SymmFlowLiteMethodConfig,
    Field(discriminator="name"),
]


class EvalConfig(ConfigModel):
    metrics: list[Literal["fid", "lpips", "clip_similarity"]] = Field(
        default_factory=lambda: ["fid", "lpips"]
    )
    batch_size: PositiveInt = 8
    show_progress: bool = True
    output_dir: Path = Path("outputs/eval")
    clip_model_name_or_path: str = "openai/clip-vit-base-patch32"


class ExperimentConfig(ConfigModel):
    experiment_name: str = "sdm_cityscapes"
    method: MethodConfig = Field(default_factory=SDMMethodConfig)
    data: DataConfig
    train: TrainConfig = Field(default_factory=TrainConfig)
    infer: InferConfig | None = None
    eval: EvalConfig = Field(default_factory=EvalConfig)
    scp_prior: SCPPriorPreparationConfig | None = None
    cardiacudc: CardiacUDAConfig | None = None

    @model_validator(mode="after")
    def validate_method_integration(self) -> "ExperimentConfig":
        self._validate_spade_layout()

        if isinstance(
            self.method,
            (
                ControlNetMethodConfig,
                SCPDiffMethodConfig,
                SemFlowMethodConfig,
                SymmFlowMethodConfig,
                SymmFlowLiteMethodConfig,
            ),
        ):
            if self.data.image_size < 8:
                raise ValueError("画像サイズとVAE縮小率から得られる潜在解像度は1以上が必要です")
            if self.data.image_size % 8 != 0:
                raise ValueError("VAEを使用する手法のimage_sizeは8で割り切れる必要があります")

        if isinstance(self.method, SCPDiffMethodConfig) and self.infer is None:
            raise ValueError("SCP-Diffにはinfer設定が必要です")

        if self.infer is not None:
            supported_samplers = {
                "sdm": {"ddpm", "ddim", "euler_discrete", "heun_discrete", "dpmpp_2m"},
                "scdm": {"ddpm", "ddim", "euler_discrete", "heun_discrete", "dpmpp_2m"},
                "controlnet": {
                    "ddpm",
                    "ddim",
                    "euler_discrete",
                    "heun_discrete",
                    "dpmpp_2m",
                },
                "scp_diff": {
                    "ddpm",
                    "ddim",
                    "euler_discrete",
                    "heun_discrete",
                    "dpmpp_2m",
                },
                "semflow": {"euler", "heun"},
                "symmflow": {"euler", "heun"},
                "symmflow_lite": {"euler", "heun"},
            }
            if (
                self.infer.sampler is not None
                and self.infer.sampler not in supported_samplers[self.method.name]
            ):
                raise ValueError(
                    f"{self.method.name}ではsampler={self.infer.sampler}を使用できません"
                )
            if self.infer.eta != 0.0 and self.infer.sampler != "ddim":
                raise ValueError("etaはDDIMサンプラーでのみ0以外を指定できます")
            if self.infer.solver_order != 2 and self.infer.sampler != "dpmpp_2m":
                raise ValueError(
                    "既定値以外のsolver_orderはDPM-Solver++サンプラーでのみ指定できます"
                )
        return self

    def _validate_spade_layout(self) -> None:
        if not isinstance(self.method, SPADEMethodConfig):
            return

        channel_mult = self.method.channel_mult
        if self.method.channels is not None:
            widths = tuple(self.method.channels)
            levels = len(widths)
        else:
            if channel_mult is None:
                default_multipliers = {
                    64: (1, 2, 3, 4),
                    128: (1, 1, 2, 3, 4),
                    256: (1, 1, 2, 2, 4, 4),
                    512: (1, 1, 2, 2, 4, 4),
                }
                channel_mult = default_multipliers.get(self.data.image_size)
                if channel_mult is None:
                    raise ValueError("channel_mult省略時のimage_sizeは64、128、256、512に限ります")
            widths = tuple(self.method.model_channels * multiplier for multiplier in channel_mult)
            levels = len(channel_mult)

        attention_resolutions = self.method.attention_resolutions
        if attention_resolutions is not None:
            valid_resolutions = {self.data.image_size // (2**level) for level in range(levels)}
            if not set(attention_resolutions) <= valid_resolutions:
                raise ValueError("attention_resolutionsはUNetの各段の画像解像度から選んでください")
            attention_widths = tuple(
                width
                for level, width in enumerate(widths)
                if self.data.image_size // (2**level) in attention_resolutions
            )
        else:
            default_resolutions = {16, 8}
            attention_widths = tuple(
                width
                for level, width in enumerate(widths)
                if self.data.image_size // (2**level) in default_resolutions
            )

        if self.method.mid_attention:
            attention_widths += (widths[-1],)
        if any(width % self.method.num_heads != 0 for width in attention_widths):
            raise ValueError("注意層のチャンネル数はnum_headsで割り切れる必要があります")
