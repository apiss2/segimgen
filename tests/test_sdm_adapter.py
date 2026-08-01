from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import usimgen.infer.diffusion as diffusion_inference
from tests.execution_helpers import build_cpu_execution_context
from usimgen.config.schema import (
    DataConfig,
    ExperimentConfig,
    InferConfig,
    SDMMethodConfig,
    TrainConfig,
)
from usimgen.core.experiment import build_method_adapter
from usimgen.methods.sdm import adapter as sdm_adapter
from usimgen.methods.sdm.model import SpatialSelfAttention


def _build_config(
    tmp_path: Path,
    *,
    image_channels: int = 3,
    num_train_timesteps: int = 1000,
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test_sdm",
        method=SDMMethodConfig(
            model_channels=16,
            channel_mult=(1, 2, 2),
            attention_resolutions=(16, 8),
            num_heads=2,
            num_res_blocks=2,
            resblock_updown=True,
            use_scale_shift_norm=True,
            no_instance=False,
            drop_rate=0.2,
            guidance_scale=1.5,
            noise_schedule="linear",
            num_train_timesteps=num_train_timesteps,
        ),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=tmp_path,
            image_size=16,
            image_channels=image_channels,
            num_classes=4,
            batch_size=1,
            num_workers=0,
        ),
        train=TrainConfig(max_steps=1, log_every=1, save_every=1, learning_rate=1e-4),
    )


def test_sdm_adapter_uses_configured_num_train_timesteps(tmp_path: Path) -> None:
    config = _build_config(tmp_path, num_train_timesteps=123)

    adapter = build_method_adapter(config, build_cpu_execution_context())

    assert adapter.noise_scheduler.config.num_train_timesteps == 123


@pytest.mark.parametrize(
    ("guidance_scale", "expected", "expected_calls"),
    [
        (0.5, 4.0, 2),
        (1.0, 6.0, 1),
        (1.5, 8.0, 2),
    ],
)
def test_sdm_predict_for_sampling_applies_guidance_for_all_non_unit_scales(
    tmp_path: Path,
    monkeypatch,
    guidance_scale: float,
    expected: float,
    expected_calls: int,
) -> None:
    adapter = build_method_adapter(
        _build_config(tmp_path),
        build_cpu_execution_context(),
    )
    adapter.guidance_scale = guidance_scale
    calls: list[torch.Tensor] = []

    def _forward(
        state: torch.Tensor,
        timesteps: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        del timesteps
        calls.append(condition)
        value = 6.0 if torch.any(condition != 0.0) else 2.0
        return torch.full_like(state, value)

    monkeypatch.setattr(adapter.model, "forward", _forward)
    state = torch.zeros(1, 3, 16, 16)
    prediction = adapter.predict_for_sampling(
        state,
        torch.tensor(10),
        {
            "condition_map": torch.ones(1, 5, 16, 16),
            "unconditional_condition": torch.zeros(1, 5, 16, 16),
        },
    )

    assert torch.all(prediction == expected)
    assert len(calls) == expected_calls


def test_sdm_adapter_train_and_infer_contract(tmp_path: Path) -> None:
    config = _build_config(tmp_path)
    adapter = build_method_adapter(config, build_cpu_execution_context())

    batch = {
        "image": torch.randn(1, 3, 16, 16),
        "mask_index": torch.zeros(1, 16, 16, dtype=torch.int64),
        "semantic_map": torch.zeros(1, 4, 16, 16),
    }
    batch["semantic_map"][:, 1, :, :] = 1.0

    metrics = adapter.train_step(batch).metrics
    assert "loss" in metrics
    assert isinstance(metrics["loss"], float)

    initial_noise = torch.zeros(1, 3, 16, 16)
    outputs = adapter.infer(batch, initial_noise=initial_noise)
    assert "generated_image" in outputs
    generated = outputs["generated_image"]
    assert generated.shape == (1, 3, 16, 16)
    assert generated.dtype == torch.float32


def test_sdm_adapter_updates_ema_only_after_optimizer_step(tmp_path: Path, monkeypatch) -> None:
    config = _build_config(tmp_path)
    config.train.gradient_accumulation_steps = 2
    config.method = config.method.model_copy(update={"ema_enabled": True})
    adapter = build_method_adapter(config, build_cpu_execution_context())
    update_calls: list[torch.nn.Module] = []
    monkeypatch.setattr(adapter.ema, "update", update_calls.append)
    batch = {
        "image": torch.randn(1, 3, 16, 16),
        "mask_index": torch.zeros(1, 16, 16, dtype=torch.int64),
        "semantic_map": torch.zeros(1, 4, 16, 16),
    }

    first_result = adapter.train_step(batch)
    second_result = adapter.train_step(batch)

    assert first_result.did_optimizer_step is False
    assert second_result.did_optimizer_step is True
    assert update_calls == [adapter.model]


def test_spatial_self_attention_handles_non_contiguous_tensor() -> None:
    module = SpatialSelfAttention(channels=32, num_heads=4)

    x = torch.randn(1, 32, 8, 8)
    x_non_contiguous = x.transpose(2, 3)
    assert not x_non_contiguous.is_contiguous()

    out = module(x_non_contiguous)
    assert out.shape == x_non_contiguous.shape


def test_sdm_adapter_enables_clipped_ddim_sampling(tmp_path: Path, monkeypatch) -> None:
    config = _build_config(tmp_path)
    config.infer = InferConfig(
        checkpoint_path=tmp_path / "dummy.pt",
        output_dir=tmp_path / "infer",
        sampler="ddim",
        num_inference_steps=2,
        eta=0.0,
    )
    adapter = build_method_adapter(config, build_cpu_execution_context())

    assert adapter.noise_scheduler.config.clip_sample is True

    batch = {
        "image": torch.randn(1, 3, 16, 16),
        "mask_index": torch.zeros(1, 16, 16, dtype=torch.int64),
        "semantic_map": torch.zeros(1, 4, 16, 16),
    }
    batch["semantic_map"][:, 1, :, :] = 1.0

    captured_calls: list[dict[str, object]] = []
    captured_schedulers = []

    def _fake_step(model_output, timestep, sample, **kwargs):
        captured_calls.append(kwargs)
        return SimpleNamespace(prev_sample=sample)

    original_builder = diffusion_inference.build_diffusion_scheduler

    def _build_scheduler(**kwargs):
        scheduler = original_builder(**kwargs)
        captured_schedulers.append(scheduler)
        monkeypatch.setattr(scheduler, "step", _fake_step)
        return scheduler

    monkeypatch.setattr(
        diffusion_inference,
        "build_diffusion_scheduler",
        _build_scheduler,
    )

    outputs = adapter.infer(batch)

    assert outputs["generated_image"].shape == (1, 3, 16, 16)
    assert len(captured_schedulers) == 1
    assert captured_schedulers[0].config.clip_sample is True
    assert len(captured_calls) == 2
    assert all(call.get("use_clipped_model_output") is True for call in captured_calls)
    assert all(call.get("eta") == 0.0 for call in captured_calls)


def test_sdm_adapter_infer_does_not_apply_condition_drop(tmp_path: Path, monkeypatch) -> None:
    config = _build_config(tmp_path)
    config.infer = InferConfig(
        checkpoint_path=tmp_path / "dummy.pt",
        output_dir=tmp_path / "infer",
        sampler="ddpm",
        num_inference_steps=2,
        eta=0.0,
    )
    adapter = build_method_adapter(config, build_cpu_execution_context())

    batch = {
        "image": torch.randn(1, 3, 16, 16),
        "mask_index": torch.zeros(1, 16, 16, dtype=torch.int64),
        "semantic_map": torch.zeros(1, 4, 16, 16),
    }
    batch["semantic_map"][:, 1, :, :] = 1.0

    def _unexpected_cond_drop(*args, **kwargs) -> torch.Tensor:
        del args, kwargs
        raise AssertionError("infer must not call _apply_cond_drop")

    original_forward = adapter.model.forward

    def _spy_forward(*args, **kwargs):
        assert adapter.model.training is False
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(sdm_adapter, "drop_condition", _unexpected_cond_drop)
    monkeypatch.setattr(adapter.model, "forward", _spy_forward)

    outputs = adapter.infer(batch)

    assert outputs["generated_image"].shape == (1, 3, 16, 16)


def test_sdm_adapter_supports_grayscale_images(tmp_path: Path) -> None:
    config = _build_config(tmp_path, image_channels=1)
    adapter = build_method_adapter(config, build_cpu_execution_context())

    batch = {
        "image": torch.randn(1, 1, 16, 16),
        "mask_index": torch.zeros(1, 16, 16, dtype=torch.int64),
        "semantic_map": torch.zeros(1, 4, 16, 16),
    }
    batch["semantic_map"][:, 1, :, :] = 1.0

    metrics = adapter.train_step(batch).metrics
    outputs = adapter.infer(batch)

    assert "loss" in metrics
    assert outputs["generated_image"].shape == (1, 1, 16, 16)
