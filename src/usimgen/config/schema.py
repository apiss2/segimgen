from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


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
    use_ema: bool = True
    seed: int | None = None
    num_inference_steps: int = 50
    sampler: str | None = None
    solver_order: int = 2
    eta: float = 0.0
    split: str = "val"
    num_samples: int = 8
    batch_size: int = 1
    prior_type: Literal["normal", "spatial", "class", "spatial_class_joint"] | None = None
    prior_stats_path: Path | None = None
    prior_diffusion_step: int = 999
    prior_spatial_scale: float = 1.0
    prior_class_scale: float = 1.0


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
