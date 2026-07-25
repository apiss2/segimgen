from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class DataConfig(BaseModel):
    dataset: Literal["standard_pairs", "cityscapes"] = "standard_pairs"
    root_dir: Path
    image_size: int = 256
    image_channels: Literal[1, 3] = 3
    num_classes: int = 19
    ignore_index: int | None = 255
    batch_size: int = 4
    num_workers: int = 4
    image_dirname: str = "images"
    mask_dirname: str = "masks"
    image_suffix: str = ""
    mask_suffix: str = ""
    mask_file_extension: str = ".png"
    image_extensions: list[str] = Field(default_factory=lambda: [".png", ".jpg", ".jpeg"])
    augment_enabled: bool = False
    augment_hflip_prob: float = 0.0
    augment_color_jitter: float = 0.0
    augment_random_resized_crop: bool = False
    augment_crop_min_scale: float = 0.8
    augment_crop_max_scale: float = 1.0


class TrainConfig(BaseModel):
    output_dir: Path = Path("outputs/sdm")
    resume_checkpoint_path: Path | None = None
    checkpoint_policy: Literal["all", "latest_only", "latest+best"] = "all"
    mixed_precision: Literal["no", "fp16", "bf16"] = "no"
    seed: int = 42
    max_steps: int = 2000
    log_every: int = 20
    save_every: int = 500
    learning_rate: float = 1e-4
    train_split: str = "train"
    gradient_accumulation_steps: int = 1
    max_grad_norm: float | None = None
    lr_scheduler: Literal["constant", "warmup_cosine", "OneCycleLR"] = "constant"
    lr_warmup_steps: int = 0
    deterministic: bool = False
    tensorboard_enabled: bool = True
    preview_enabled: bool = True
    preview_use_ema: bool = False
    preview_num_samples: int = 4
    preview_seed: int = 123
    preview_split: str = "val"
    validation_every: int = 0
    validation_split: str = "val"
    validation_seed: int = 321
    validation_batch_size: int = 4
    validation_num_loss_batches: int = 4
    validation_num_samples: int = 16
    validation_metrics: list[Literal["fid", "lpips", "clip_similarity"]] = Field(
        default_factory=lambda: ["fid", "clip_similarity"]
    )
    validation_use_ema: bool = True
    validation_clip_model_name_or_path: str = "openai/clip-vit-base-patch32"
    best_checkpoint_metric: Literal["loss", "fid", "lpips", "clip_similarity"] = "loss"
    best_checkpoint_mode: Literal["auto", "min", "max"] = "auto"


class InferConfig(BaseModel):
    checkpoint_path: Path
    output_dir: Path = Path("outputs/infer")
    overwrite_output: bool = False
    use_ema: bool = True
    seed: int | None = None
    num_inference_steps: int = Field(default=50, ge=1)
    sampler: str | None = None
    solver_order: int = Field(default=2, ge=1, le=3)
    eta: float = 0.0
    split: str = "val"
    num_samples: int = Field(default=8, ge=1)
    batch_size: int = Field(default=1, ge=1)
    prior_type: Literal["normal", "spatial", "categorical", "spatial_class_joint"] = "normal"
    prior_stats_path: Path | None = None
    prior_diffusion_step: int = Field(default=999, ge=0, le=999)

    @model_validator(mode="after")
    def validate_sampler_options(self) -> "InferConfig":
        sampler = self.sampler.lower() if self.sampler is not None else None
        if self.eta != 0.0 and sampler != "ddim":
            raise ValueError("etaはDDIMサンプラーでのみ0以外を指定できます")
        if "solver_order" in self.model_fields_set and sampler != "dpmpp_2m":
            raise ValueError("solver_orderはDPM-Solver++サンプラーでのみ指定できます")
        return self


class SCPPriorPreparationConfig(BaseModel):
    output_path: Path
    split: str | None = None
    minimum_sample_count: int = Field(default=1, ge=1)
    minimum_variance: float = Field(default=1e-6, ge=0.0)
    batch_size: int | None = Field(default=None, ge=1)
    disable_augmentation: bool = True
    overwrite: bool = False
    vae_pretrained_model_name_or_path: str | None = None
    vae_subfolder: str | None = None


class MethodConfig(BaseModel):
    name: Literal[
        "sdm",
        "scdm",
        "controlnet",
        "scp_diff",
        "semflow",
        "symmflow",
        "symmflow_lite",
    ] = "sdm"
    params: dict[str, int | float | str | bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_controlnet_params(self) -> "MethodConfig":
        if self.name != "controlnet":
            return self

        source = self.params.get("base_unet_pretrained_model_name_or_path")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                "ControlNetにはbase_unet_pretrained_model_name_or_pathの指定が必要です"
            )

        if "guidance_scale" in self.params:
            raise ValueError(
                "ControlNet基準実装ではguidance_scaleを使用できません。"
                "conditioning_scaleを指定してください"
            )
        if "model_channels" in self.params:
            raise ValueError(
                "ControlNetのモデル構成は事前学習済み基底UNetから取得するため"
                "model_channelsを指定できません"
            )
        if "freeze_vae" in self.params and self.params["freeze_vae"] is not True:
            raise ValueError("ControlNet基準実装ではfreeze_vae: falseを指定できません")

        context_source = self.params.get("base_unet_fixed_context_source")
        allowed_context_sources = {"stable_diffusion", "artifact", "none"}
        if context_source not in allowed_context_sources:
            raise ValueError(
                "ControlNetにはbase_unet_fixed_context_sourceとして"
                "stable_diffusion、artifact、noneのいずれかを指定してください"
            )
        if context_source == "artifact":
            context_path = self.params.get("base_unet_fixed_context_path")
            if not isinstance(context_path, str) or not context_path.strip():
                raise ValueError("artifact方式ではbase_unet_fixed_context_pathの指定が必要です")
        return self


class EvalConfig(BaseModel):
    metrics: list[Literal["fid", "lpips", "clip_similarity"]] = Field(
        default_factory=lambda: ["fid", "lpips"]
    )
    batch_size: int = 8
    show_progress: bool = True
    output_dir: Path = Path("outputs/eval")
    clip_model_name_or_path: str = "openai/clip-vit-base-patch32"


class ExperimentConfig(BaseModel):
    experiment_name: str = "sdm_cityscapes"
    method: MethodConfig = Field(default_factory=MethodConfig)
    data: DataConfig
    train: TrainConfig = Field(default_factory=TrainConfig)
    infer: InferConfig | None = None
    eval: EvalConfig = Field(default_factory=EvalConfig)
    scp_prior: SCPPriorPreparationConfig | None = None

    @model_validator(mode="after")
    def validate_scp_diff_infer(self) -> "ExperimentConfig":
        if self.method.name != "scp_diff" or self.infer is None:
            return self
        if self.infer.prior_type != "normal" and self.infer.prior_stats_path is None:
            raise ValueError("SCP-Diffではnormal以外のprior_typeにprior_stats_pathが必要です")
        return self
