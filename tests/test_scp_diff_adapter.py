from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, UNet2DConditionModel
from pydantic import ValidationError

import usimgen.infer.diffusion as diffusion_inference
from tests.execution_helpers import build_cpu_execution_context
from usimgen.config.schema import (
    ControlNetMethodConfig,
    DataConfig,
    ExperimentConfig,
    InferConfig,
    SCPDiffMethodConfig,
    TrainConfig,
)
from usimgen.core.ema import ModuleEMA
from usimgen.core.experiment import build_method_adapter
from usimgen.infer.solvers import build_diffusion_scheduler
from usimgen.methods.controlnet import adapter as controlnet_adapter
from usimgen.methods.controlnet.model import MaskOnlyControlNet
from usimgen.methods.scp_diff import adapter as scp_diff_adapter
from usimgen.methods.scp_diff.prior import (
    FORMAT_VERSION,
    SCPPriorStatistics,
    save_scp_prior,
)


class _DummyLatentAutoencoder(torch.nn.Module):
    def __init__(
        self,
        pretrained_model_name_or_path: str,
        subfolder: str | None = None,
        freeze: bool = True,
        image_channels: int = 3,
    ) -> None:
        super().__init__()
        del pretrained_model_name_or_path, subfolder, freeze
        self.image_channels = image_channels
        self.vae = SimpleNamespace(
            config=SimpleNamespace(
                latent_channels=4,
                scaling_factor=1.0,
                block_out_channels=(16, 32, 64, 64),
            )
        )

    @property
    def latent_channels(self) -> int:
        return 4

    @property
    def spatial_scale_factor(self) -> int:
        return 8

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            latent[:, : self.image_channels],
            scale_factor=8,
            mode="nearest",
        )


class _RuntimeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.controlnet = torch.nn.Identity()
        self.seen_timesteps: list[int] = []

    def forward(
        self,
        latent: torch.Tensor,
        timesteps: torch.Tensor,
        semantic_map: torch.Tensor,
    ) -> torch.Tensor:
        del semantic_map
        self.seen_timesteps.append(int(timesteps[0].item()))
        return torch.zeros_like(latent)


class _RuntimeAutoencoder(torch.nn.Module):
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return latent


class _FakeScheduler:
    def __init__(self, timesteps: list[int]) -> None:
        self._configured_timesteps = torch.tensor(timesteps, dtype=torch.long)
        self.timesteps = self._configured_timesteps.clone()
        self.config = SimpleNamespace(num_train_timesteps=1000, clip_sample=False)
        self.init_noise_sigma = 1.0
        self.add_noise_timestep: int | None = None
        self.add_noise_x0: torch.Tensor | None = None

    def set_timesteps(self, steps: int, device: torch.device | None = None) -> None:
        del steps
        self.timesteps = self._configured_timesteps.to(device=device)

    def scale_model_input(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        del timestep
        return sample

    def add_noise(
        self,
        x0: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        self.add_noise_timestep = int(timesteps[0].item())
        self.add_noise_x0 = x0.detach().clone()
        return x0 + noise

    def step(
        self,
        noise_pred: torch.Tensor,
        timestep: torch.Tensor,
        current: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> SimpleNamespace:
        del noise_pred, timestep, generator
        return SimpleNamespace(prev_sample=current)


def _save_tiny_base_unet(root: Path) -> tuple[Path, Path]:
    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(16, 32),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=8,
        attention_head_dim=4,
        norm_num_groups=4,
    )
    unet_path = root / "base_unet"
    unet.save_pretrained(unet_path, safe_serialization=False)
    context_path = root / "fixed_context.pt"
    torch.save({"fixed_context": torch.ones(1, 3, 8)}, context_path)
    return unet_path, context_path


def _controlnet_method_config(
    unet_path: Path,
    context_path: Path,
) -> ControlNetMethodConfig:
    return ControlNetMethodConfig(
        base_unet_pretrained_model_name_or_path=str(unet_path),
        base_unet_fixed_context_source="artifact",
        base_unet_fixed_context_path=context_path,
        conditioning_scale=0.75,
        noise_schedule="linear",
        freeze_vae=True,
        vae_pretrained_model_name_or_path="dummy/vae",
    )


def _config(
    tmp_path: Path,
    *,
    method_name: str = "scp_diff",
    prior_type: str = "normal",
    prior_stats_path: Path | None = None,
    prior_diffusion_step: int = 999,
    seed: int = 123,
    method_config: ControlNetMethodConfig | SCPDiffMethodConfig | None = None,
    image_size: int = 64,
    num_classes: int = 2,
) -> ExperimentConfig:
    if method_config is None:
        common_fields = {
            "base_unet_pretrained_model_name_or_path": "dummy/unet",
            "base_unet_fixed_context_source": "none",
            "conditioning_scale": 1.0,
            "noise_schedule": "linear",
            "freeze_vae": True,
            "vae_pretrained_model_name_or_path": "dummy/vae",
        }
        if method_name == "controlnet":
            method_config = ControlNetMethodConfig(**common_fields)
        else:
            method_config = SCPDiffMethodConfig(
                **common_fields,
                prior_type=prior_type,
                prior_stats_path=prior_stats_path,
                prior_diffusion_step=prior_diffusion_step,
            )
    return ExperimentConfig(
        experiment_name="test_scp_diff",
        method=method_config,
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=tmp_path,
            image_size=image_size,
            num_classes=num_classes,
            ignore_index=255,
            batch_size=1,
            num_workers=0,
        ),
        train=TrainConfig(train_split="train"),
        infer=InferConfig(
            checkpoint_path=tmp_path / "controlnet.pt",
            use_ema=False,
            seed=seed,
            num_inference_steps=4,
        ),
    )


def _statistics(
    *,
    spatial_mean: np.ndarray | None = None,
    spatial_variance: np.ndarray | None = None,
    category_mean: np.ndarray | None = None,
    category_variance: np.ndarray | None = None,
    category_count: np.ndarray | None = None,
    joint_mean: np.ndarray | None = None,
    joint_variance: np.ndarray | None = None,
    joint_count: np.ndarray | None = None,
    minimum_variance: float = 0.25,
    minimum_sample_count: int = 2,
) -> SCPPriorStatistics:
    spatial_mean = (
        np.arange(8, dtype=np.float64).reshape(2, 2, 2) if spatial_mean is None else spatial_mean
    )
    spatial_variance = (
        np.full((2, 2, 2), 4.0, dtype=np.float64) if spatial_variance is None else spatial_variance
    )
    category_mean = (
        np.array([[1.0, 10.0], [2.0, 20.0]], dtype=np.float64)
        if category_mean is None
        else category_mean
    )
    category_variance = (
        np.array([[1.0, 4.0], [9.0, 16.0]], dtype=np.float64)
        if category_variance is None
        else category_variance
    )
    category_count = np.array([4, 4], dtype=np.int64) if category_count is None else category_count
    joint_mean = np.zeros((2, 2, 2, 2), dtype=np.float64) if joint_mean is None else joint_mean
    joint_variance = (
        np.zeros((2, 2, 2, 2), dtype=np.float64) if joint_variance is None else joint_variance
    )
    joint_count = np.zeros((2, 2, 2), dtype=np.int64) if joint_count is None else joint_count
    return SCPPriorStatistics(
        spatial_mean=spatial_mean,
        spatial_variance=spatial_variance,
        category_mean=category_mean,
        category_variance=category_variance,
        category_count=category_count,
        joint_mean=joint_mean,
        joint_variance=joint_variance,
        joint_count=joint_count,
        metadata={
            "minimum_variance": minimum_variance,
            "minimum_sample_count": minimum_sample_count,
        },
    )


def _sampling_adapter(
    tmp_path: Path,
    *,
    prior_type: str,
    statistics: SCPPriorStatistics,
    prior_diffusion_step: int = 999,
) -> scp_diff_adapter.SCPDiffAdapter:
    config = _config(
        tmp_path,
        prior_type=prior_type,
        prior_stats_path=tmp_path / "prior",
        prior_diffusion_step=prior_diffusion_step,
    )
    adapter = scp_diff_adapter.SCPDiffAdapter(
        config=config,
        execution_context=build_cpu_execution_context(seed=config.infer.seed),
    )
    adapter.device = torch.device("cpu")
    adapter.latent_channels = 2
    adapter.vae_scale_factor = 1
    adapter.prior_type = prior_type
    adapter.prior_diffusion_step = prior_diffusion_step
    adapter.prior_statistics = statistics
    return adapter


def _expected_sample(
    mean: torch.Tensor,
    variance: torch.Tensor,
    *,
    seed: int,
    minimum_variance: float = 0.25,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(
        mean.shape,
        generator=generator,
        dtype=mean.dtype,
    )
    return mean + variance.clamp_min(minimum_variance).sqrt() * noise


def test_scp_diff_loads_controlnet_checkpoint_without_training_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unet_path, context_path = _save_tiny_base_unet(tmp_path)
    controlnet_method = _controlnet_method_config(unet_path, context_path)
    scp_diff_method = SCPDiffMethodConfig(
        **controlnet_method.model_dump(exclude={"name"}),
    )

    def _build_autoencoder(*, context, source, subfolder, freeze, image_channels):
        return _DummyLatentAutoencoder(
            pretrained_model_name_or_path=source,
            subfolder=subfolder,
            freeze=freeze,
            image_channels=image_channels,
        ).to(context.device)

    monkeypatch.setattr(
        controlnet_adapter,
        "build_latent_autoencoder",
        _build_autoencoder,
    )

    controlnet = build_method_adapter(
        _config(
            tmp_path,
            method_name="controlnet",
            method_config=controlnet_method,
        ),
        build_cpu_execution_context(seed=123),
    )
    checkpoint_path = tmp_path / "controlnet.pt"
    controlnet.save_checkpoint(str(checkpoint_path))

    scp_diff = build_method_adapter(
        _config(
            tmp_path,
            method_config=scp_diff_method,
        ),
        build_cpu_execution_context(seed=123),
    )
    scp_diff.load_checkpoint(str(checkpoint_path))

    assert isinstance(scp_diff.model, MaskOnlyControlNet)
    assert not hasattr(scp_diff, "optimizer")
    assert not hasattr(scp_diff, "optimization")
    assert not hasattr(scp_diff, "class_prior_embedding")
    for expected, actual in zip(
        controlnet.model.controlnet.parameters(),
        scp_diff.model.controlnet.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)
    with pytest.raises(NotImplementedError, match="推論専用"):
        scp_diff.train_step({})
    with pytest.raises(NotImplementedError, match="学習損失"):
        scp_diff.validation_step({})


def test_scp_diff_rejects_non_controlnet_checkpoint(tmp_path: Path) -> None:
    adapter = scp_diff_adapter.SCPDiffAdapter(
        config=_config(tmp_path),
        execution_context=build_cpu_execution_context(seed=123),
    )
    adapter.checkpoint_metadata = {}
    checkpoint_path = tmp_path / "scp_diff.pt"
    torch.save({"method": "scp_diff"}, checkpoint_path)

    with pytest.raises(ValueError, match="必須項目"):
        adapter.load_checkpoint(str(checkpoint_path))


def test_normal_uses_same_initial_state_and_all_timesteps_as_controlnet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controlnet = controlnet_adapter.ControlNetAdapter(
        config=_config(tmp_path, method_name="controlnet"),
        execution_context=build_cpu_execution_context(seed=123),
    )
    scp_diff = scp_diff_adapter.SCPDiffAdapter(
        config=_config(tmp_path),
        execution_context=build_cpu_execution_context(seed=123),
    )
    captured: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _capture_sampling(
        engine,
        method,
        batch,
        *,
        plan,
        shape,
        num_inference_steps,
        **kwargs,
    ):
        del method, kwargs
        scheduler = engine.training_scheduler
        scheduler.set_timesteps(
            num_inference_steps,
            device=engine.execution_context.device,
        )
        prepared = plan.prepare(
            scheduler=scheduler,
            shape=shape,
            batch=batch,
            execution_context=engine.execution_context,
        )
        actual_timesteps = scheduler.timesteps if prepared.timesteps is None else prepared.timesteps
        captured[engine.method_name] = (
            prepared.state.detach().clone(),
            actual_timesteps.detach().clone(),
        )
        return prepared.state

    monkeypatch.setattr(
        diffusion_inference.DiffusionInferenceEngine,
        "sample",
        _capture_sampling,
    )
    for name, adapter in (("controlnet", controlnet), ("scp_diff", scp_diff)):
        scheduler = _FakeScheduler([900, 600, 300, 0])
        adapter.device = torch.device("cpu")
        adapter.latent_channels = 2
        adapter.vae_scale_factor = 1
        adapter.model = _RuntimeModel()
        adapter.autoencoder = _RuntimeAutoencoder()
        adapter.noise_scheduler = scheduler
        adapter.inference_generator = None
        adapter.ema = ModuleEMA(decay=0.999, enabled=False)
        adapter.ema_use_for_infer = False
        monkeypatch.setattr(adapter, "_ema_scope", lambda _: nullcontext())
        if name == "scp_diff":
            adapter.prior_type = "normal"

        torch.manual_seed(2026)
        adapter.infer(
            {
                "semantic_map": torch.ones(1, 2, 2, 2),
                "mask_index": torch.zeros(1, 2, 2, dtype=torch.long),
            }
        )

    torch.testing.assert_close(captured["scp_diff"][0], captured["controlnet"][0])
    torch.testing.assert_close(captured["scp_diff"][1], captured["controlnet"][1])
    assert captured["scp_diff"][1].tolist() == [900, 600, 300, 0]


def test_spatial_prior_samples_saved_mean_and_variance(tmp_path: Path) -> None:
    statistics = _statistics(
        spatial_variance=np.zeros((2, 2, 2), dtype=np.float64),
    )
    adapter = _sampling_adapter(
        tmp_path,
        prior_type="spatial",
        statistics=statistics,
    )
    generator = adapter._prior_generator()

    actual = adapter._sample_prior_x0(
        torch.zeros(1, 4, 4, dtype=torch.long),
        shape=(1, 2, 2, 2),
        dtype=torch.float64,
        generator=generator,
    )
    mean = torch.from_numpy(statistics.spatial_mean).unsqueeze(0)
    variance = torch.from_numpy(statistics.spatial_variance).unsqueeze(0)
    expected = _expected_sample(mean, variance, seed=123)

    torch.testing.assert_close(actual, expected)
    assert adapter._prior_generator() is generator


def test_categorical_prior_uses_resized_mask_statistics(tmp_path: Path) -> None:
    statistics = _statistics()
    adapter = _sampling_adapter(
        tmp_path,
        prior_type="categorical",
        statistics=statistics,
    )
    mask_index = torch.tensor(
        [
            [
                [0, 0, 1, 1],
                [0, 0, 1, 1],
                [1, 1, 0, 0],
                [1, 1, 0, 0],
            ]
        ],
        dtype=torch.long,
    )
    generator = torch.Generator(device="cpu").manual_seed(12)

    actual = adapter._sample_prior_x0(
        mask_index,
        shape=(1, 2, 2, 2),
        dtype=torch.float64,
        generator=generator,
    )
    resized_mask = torch.tensor([[[0, 1], [1, 0]]])
    mean = torch.from_numpy(statistics.category_mean)[resized_mask].permute(0, 3, 1, 2)
    variance = torch.from_numpy(statistics.category_variance)[resized_mask].permute(0, 3, 1, 2)
    expected = _expected_sample(mean, variance, seed=12)

    torch.testing.assert_close(actual, expected)


def test_joint_prior_falls_back_only_when_joint_count_is_insufficient(
    tmp_path: Path,
) -> None:
    joint_mean = np.full((2, 2, 2, 2), 100.0, dtype=np.float64)
    joint_variance = np.full((2, 2, 2, 2), 25.0, dtype=np.float64)
    joint_count = np.ones((2, 2, 2), dtype=np.int64)
    joint_count[0, 0, 0] = 2
    statistics = _statistics(
        joint_mean=joint_mean,
        joint_variance=joint_variance,
        joint_count=joint_count,
        minimum_sample_count=2,
    )
    adapter = _sampling_adapter(
        tmp_path,
        prior_type="spatial_class_joint",
        statistics=statistics,
    )
    mask_index = torch.tensor([[[0, 1], [1, 0]]])
    generator = torch.Generator(device="cpu").manual_seed(13)

    actual = adapter._sample_prior_x0(
        mask_index,
        shape=(1, 2, 2, 2),
        dtype=torch.float64,
        generator=generator,
    )
    category_mean = torch.from_numpy(statistics.category_mean)[mask_index]
    category_variance = torch.from_numpy(statistics.category_variance)[mask_index]
    selected_mean = category_mean.clone()
    selected_variance = category_variance.clone()
    selected_mean[0, 0, 0] = torch.tensor([100.0, 100.0])
    selected_variance[0, 0, 0] = torch.tensor([25.0, 25.0])
    expected = _expected_sample(
        selected_mean.permute(0, 3, 1, 2),
        selected_variance.permute(0, 3, 1, 2),
        seed=13,
    )

    torch.testing.assert_close(actual, expected)


def test_joint_prior_rejects_invalid_category_fallback(tmp_path: Path) -> None:
    statistics = _statistics(
        category_count=np.array([4, 0], dtype=np.int64),
        joint_count=np.zeros((2, 2, 2), dtype=np.int64),
    )
    adapter = _sampling_adapter(
        tmp_path,
        prior_type="spatial_class_joint",
        statistics=statistics,
    )

    with pytest.raises(ValueError, match="カテゴリ事前統計"):
        adapter._sample_prior_x0(
            torch.ones(1, 2, 2, dtype=torch.long),
            shape=(1, 2, 2, 2),
            dtype=torch.float32,
            generator=torch.Generator(device="cpu").manual_seed(1),
        )


@pytest.mark.parametrize("prior_type", ["categorical", "spatial_class_joint"])
def test_class_based_prior_uses_spatial_statistics_for_ignore_index(
    tmp_path: Path,
    prior_type: str,
) -> None:
    spatial_mean = np.array(
        [
            [[10.0, 11.0], [12.0, 13.0]],
            [[20.0, 21.0], [22.0, 23.0]],
        ],
        dtype=np.float64,
    )
    spatial_variance = np.array(
        [
            [[1.0, 4.0], [9.0, 16.0]],
            [[25.0, 36.0], [49.0, 64.0]],
        ],
        dtype=np.float64,
    )
    statistics = _statistics(
        spatial_mean=spatial_mean,
        spatial_variance=spatial_variance,
        category_count=np.array([0, 4], dtype=np.int64),
        joint_count=np.zeros((2, 2, 2), dtype=np.int64),
    )
    adapter = _sampling_adapter(
        tmp_path,
        prior_type=prior_type,
        statistics=statistics,
    )
    mask_index = torch.tensor([[[255, 1], [1, 255]]])
    generator = torch.Generator(device="cpu").manual_seed(14)

    actual = adapter._sample_prior_x0(
        mask_index,
        shape=(1, 2, 2, 2),
        dtype=torch.float64,
        generator=generator,
    )

    category_mean = torch.from_numpy(statistics.category_mean[1]).view(1, 1, 1, 2)
    category_variance = torch.from_numpy(statistics.category_variance[1]).view(1, 1, 1, 2)
    mean = category_mean.expand(1, 2, 2, 2).clone()
    variance = category_variance.expand(1, 2, 2, 2).clone()
    ignored = mask_index == 255
    spatial_mean_hwc = torch.from_numpy(spatial_mean).permute(1, 2, 0)
    spatial_variance_hwc = torch.from_numpy(spatial_variance).permute(1, 2, 0)
    mean[ignored] = spatial_mean_hwc[ignored[0]]
    variance[ignored] = spatial_variance_hwc[ignored[0]]
    expected = _expected_sample(
        mean.permute(0, 3, 1, 2),
        variance.permute(0, 3, 1, 2),
        seed=14,
    )

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("prior_type", ["categorical", "spatial_class_joint"])
def test_class_based_prior_still_rejects_non_ignored_out_of_range_class(
    tmp_path: Path,
    prior_type: str,
) -> None:
    adapter = _sampling_adapter(
        tmp_path,
        prior_type=prior_type,
        statistics=_statistics(),
    )

    with pytest.raises(ValueError, match="対象外クラス"):
        adapter._sample_prior_x0(
            torch.tensor([[[255, 2], [0, 1]]]),
            shape=(1, 2, 2, 2),
            dtype=torch.float32,
            generator=torch.Generator(device="cpu").manual_seed(1),
        )


@pytest.mark.parametrize(
    "sampler",
    ["ddim", "euler_discrete", "heun_discrete"],
)
def test_prior_initial_state_matches_selected_inference_scheduler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sampler: str,
) -> None:
    training_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_schedule="linear",
    )
    scheduler = build_diffusion_scheduler(
        sampler=sampler,
        training_scheduler=training_scheduler,
    )
    scheduler.set_timesteps(10, device=torch.device("cpu"))
    adapter = _sampling_adapter(
        tmp_path,
        prior_type="spatial",
        statistics=_statistics(),
        prior_diffusion_step=650,
    )
    adapter.noise_scheduler = training_scheduler
    prior_x0 = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
    diffusion_noise = torch.full_like(prior_x0, 0.25)
    monkeypatch.setattr(
        adapter,
        "_sample_prior_x0",
        lambda *args, **kwargs: prior_x0,
    )

    def _reject_training_scheduler(*args, **kwargs):
        del args, kwargs
        raise AssertionError("学習用scheduler.add_noiseが呼ばれました")

    monkeypatch.setattr(training_scheduler, "add_noise", _reject_training_scheduler)
    inference_add_noise = scheduler.add_noise
    add_noise_timesteps: list[torch.Tensor] = []

    def _record_inference_add_noise(
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        add_noise_timesteps.append(timesteps.detach().clone())
        return inference_add_noise(original_samples, noise, timesteps)

    monkeypatch.setattr(scheduler, "add_noise", _record_inference_add_noise)

    expected_scheduler = build_diffusion_scheduler(
        sampler=sampler,
        training_scheduler=DDPMScheduler(
            num_train_timesteps=1000,
            beta_schedule="linear",
        ),
    )
    expected_scheduler.set_timesteps(10, device=torch.device("cpu"))
    eligible_positions = torch.nonzero(
        expected_scheduler.timesteps <= adapter.prior_diffusion_step,
        as_tuple=False,
    ).flatten()
    selected_timestep = expected_scheduler.timesteps[eligible_positions[0]]
    if hasattr(expected_scheduler, "index_for_timestep"):
        expected_start_index = expected_scheduler.index_for_timestep(selected_timestep)
    else:
        expected_start_index = int(eligible_positions[0].item())
    selected_timestep = expected_scheduler.timesteps[expected_start_index]
    if hasattr(expected_scheduler, "set_begin_index"):
        expected_scheduler.set_begin_index(expected_start_index)
    expected = expected_scheduler.add_noise(
        prior_x0,
        diffusion_noise,
        selected_timestep.expand(prior_x0.shape[0]),
    )

    prepared = scp_diff_adapter.SCPDiffSamplingPlan(
        adapter=adapter,
        initial_noise=diffusion_noise,
    ).prepare(
        scheduler=scheduler,
        shape=prior_x0.shape,
        batch={"semantic_map": torch.ones(1, 2, 2, 2)},
        execution_context=adapter.execution_context,
    )

    torch.testing.assert_close(prepared.state, expected)
    torch.testing.assert_close(
        prepared.timesteps,
        scheduler.timesteps[expected_start_index:],
    )
    assert prepared.timesteps[0].item() == selected_timestep.item()
    assert adapter.actual_prior_timestep == int(selected_timestep.round().item())
    assert len(add_noise_timesteps) == 1
    torch.testing.assert_close(
        add_noise_timesteps[0],
        selected_timestep.expand(prior_x0.shape[0]),
    )
    if hasattr(scheduler, "begin_index"):
        assert scheduler.begin_index == expected_start_index


def test_non_normal_inference_starts_at_resolved_prior_timestep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statistics = _statistics()
    adapter = _sampling_adapter(
        tmp_path,
        prior_type="spatial",
        statistics=statistics,
        prior_diffusion_step=650,
    )
    scheduler = _FakeScheduler([900, 600, 300, 0])
    model = _RuntimeModel()
    adapter.model = model
    adapter.autoencoder = _RuntimeAutoencoder()
    adapter.noise_scheduler = scheduler
    adapter.inference_generator = None
    adapter.ema = ModuleEMA(decay=0.999, enabled=False)
    adapter.ema_use_for_infer = False
    monkeypatch.setattr(
        diffusion_inference,
        "build_diffusion_scheduler",
        lambda **kwargs: scheduler,
    )

    adapter.infer(
        {
            "semantic_map": torch.ones(1, 2, 2, 2),
        },
        initial_noise=torch.zeros(1, 2, 2, 2),
    )

    assert adapter.actual_prior_timestep == 600
    assert scheduler.add_noise_timestep == 600
    assert model.seen_timesteps == [600, 300, 0]
    assert all(timestep <= 650 for timestep in model.seen_timesteps)


def _disk_statistics() -> SCPPriorStatistics:
    joint_count = np.zeros((2, 2, 2), dtype=np.int64)
    joint_count[:, :, 0] = 1
    return SCPPriorStatistics(
        spatial_mean=np.zeros((2, 2, 2), dtype=np.float64),
        spatial_variance=np.zeros((2, 2, 2), dtype=np.float64),
        category_mean=np.zeros((2, 2), dtype=np.float64),
        category_variance=np.zeros((2, 2), dtype=np.float64),
        category_count=np.array([4, 0], dtype=np.int64),
        joint_mean=np.zeros((2, 2, 2, 2), dtype=np.float64),
        joint_variance=np.zeros((2, 2, 2, 2), dtype=np.float64),
        joint_count=joint_count,
        metadata={
            "format_version": FORMAT_VERSION,
            "dataset": "standard_pairs",
            "split": "train",
            "image_count": 1,
            "vae": {"source": "dummy/vae", "subfolder": None},
            "vae_scaling_factor": 1.0,
            "latent_shape": [2, 2, 2],
            "num_classes": 2,
            "ignore_index": 255,
            "minimum_sample_count": 2,
            "minimum_variance": 0.25,
        },
    )


@pytest.mark.parametrize(
    ("prior_type", "prior_stats_path", "error_type"),
    [
        ("spatial", Path("missing"), FileNotFoundError),
        ("categorical", Path("shape_mismatch"), ValueError),
    ],
)
def test_prior_statistics_file_missing_and_shape_mismatch_raise(
    tmp_path: Path,
    prior_type: str,
    prior_stats_path: Path,
    error_type: type[Exception],
) -> None:
    resolved_path = tmp_path / prior_stats_path
    if prior_stats_path.name == "shape_mismatch":
        save_scp_prior(_disk_statistics(), resolved_path)
    config = _config(
        tmp_path,
        prior_type=prior_type,
        prior_stats_path=resolved_path,
        image_size=64,
    )
    adapter = scp_diff_adapter.SCPDiffAdapter(
        config=config,
        execution_context=build_cpu_execution_context(seed=config.infer.seed),
    )
    adapter.latent_channels = 2
    adapter.vae_scale_factor = 8
    adapter.autoencoder = _DummyLatentAutoencoder(pretrained_model_name_or_path="dummy/vae")

    with pytest.raises(error_type):
        adapter._load_prior_statistics()


def test_prior_configuration_rejects_unknown_type_missing_file_and_invalid_step(
    tmp_path: Path,
) -> None:
    common = {
        "base_unet_pretrained_model_name_or_path": "dummy/unet",
        "base_unet_fixed_context_source": "none",
    }
    with pytest.raises(ValidationError, match="prior_type"):
        SCPDiffMethodConfig(**common, prior_type="unknown")
    with pytest.raises(ValidationError, match="prior_stats_path"):
        _config(tmp_path, prior_type="spatial")
    with pytest.raises(ValidationError, match="prior_diffusion_step"):
        SCPDiffMethodConfig(**common, prior_diffusion_step=1000)
