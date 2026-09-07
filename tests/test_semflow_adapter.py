from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.execution_helpers import build_cpu_execution_context
from usimgen.config.schema import (
    DataConfig,
    ExperimentConfig,
    InferConfig,
    SemFlowMethodConfig,
    TrainConfig,
)
from usimgen.core.experiment import build_method_adapter
from usimgen.methods.semflow import adapter as semflow_adapter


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
        self._latent_channels = 4
        self.image_channels = image_channels
        self.scale = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.vae = SimpleNamespace(config=SimpleNamespace(latent_channels=4, scaling_factor=1.0))

    def encode(
        self,
        image: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        del generator
        down = F.interpolate(image, size=(max(image.shape[2] // 8, 1), max(image.shape[3] // 8, 1)))
        if down.shape[1] < self._latent_channels:
            pad = torch.zeros(
                (
                    down.shape[0],
                    self._latent_channels - down.shape[1],
                    down.shape[2],
                    down.shape[3],
                ),
                device=down.device,
                dtype=down.dtype,
            )
            down = torch.cat([down, pad], dim=1)
        return down[:, : self._latent_channels, :, :]

    def encode_mode(self, image: torch.Tensor) -> torch.Tensor:
        return self.encode(image)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(latent[:, : self.image_channels, :, :], scale_factor=8, mode="nearest")
        return up.clamp(-1.0, 1.0)

    @property
    def latent_channels(self) -> int:
        return self._latent_channels


class _DummySemFlowModel(torch.nn.Module):
    def __init__(self, **kwargs) -> None:
        super().__init__()
        del kwargs
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, state: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        del timesteps
        return state * 0.0 + self.scale


def _build_dummy_autoencoder(
    *,
    context,
    source: str,
    subfolder: str | None,
    freeze: bool,
    image_channels: int,
) -> _DummyLatentAutoencoder:
    return _DummyLatentAutoencoder(
        pretrained_model_name_or_path=source,
        subfolder=subfolder,
        freeze=freeze,
        image_channels=image_channels,
    ).to(context.device)


def _build_config(tmp_path: Path, *, image_channels: int = 3) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test_semflow",
        method=SemFlowMethodConfig(),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=tmp_path,
            image_size=64,
            image_channels=image_channels,
            num_classes=4,
            batch_size=1,
            num_workers=0,
        ),
        train=TrainConfig(max_steps=1, log_every=1, save_every=1, learning_rate=1e-4),
    )


def _patch_semflow_dependencies(monkeypatch) -> None:
    monkeypatch.setattr(semflow_adapter, "build_latent_autoencoder", _build_dummy_autoencoder)
    monkeypatch.setattr(semflow_adapter, "SemFlowUNet", _DummySemFlowModel)


def test_semflow_adapter_train_and_infer_contract(tmp_path: Path, monkeypatch) -> None:
    _patch_semflow_dependencies(monkeypatch)

    config = _build_config(tmp_path)
    adapter = build_method_adapter(config, build_cpu_execution_context())

    batch = {
        "image": torch.randn(1, 3, 64, 64),
        "mask_index": torch.zeros(1, 64, 64, dtype=torch.int64),
        "semantic_map": torch.zeros(1, 4, 64, 64),
    }
    batch["semantic_map"][:, 1, :, :] = 1.0

    metrics = adapter.train_step(batch).metrics
    assert "loss" in metrics
    assert isinstance(metrics["loss"], float)

    outputs = adapter.infer(batch)
    assert "generated_image" in outputs
    generated = outputs["generated_image"]
    assert generated.shape == (1, 3, 64, 64)
    assert generated.dtype == torch.float32


def test_semflow_adapter_supports_grayscale_images(tmp_path: Path, monkeypatch) -> None:
    _patch_semflow_dependencies(monkeypatch)

    config = _build_config(tmp_path, image_channels=1)
    adapter = build_method_adapter(config, build_cpu_execution_context())

    batch = {
        "image": torch.randn(1, 1, 64, 64),
        "mask_index": torch.zeros(1, 64, 64, dtype=torch.int64),
        "semantic_map": torch.zeros(1, 4, 64, 64),
    }
    batch["semantic_map"][:, 1, :, :] = 1.0

    metrics = adapter.train_step(batch).metrics
    outputs = adapter.infer(batch)

    assert "loss" in metrics
    assert outputs["generated_image"].shape == (1, 1, 64, 64)


def test_semflow_adapter_rejects_initial_noise(tmp_path: Path, monkeypatch) -> None:
    _patch_semflow_dependencies(monkeypatch)

    adapter = build_method_adapter(_build_config(tmp_path), build_cpu_execution_context())
    batch = {"semantic_map": torch.zeros(1, 4, 64, 64)}

    with pytest.raises(ValueError, match="マスク潜在表現を初期状態"):
        adapter.infer(batch, initial_noise=torch.zeros(1, 4, 8, 8))


def test_semflow_inference_advances_from_zero_to_one(tmp_path: Path, monkeypatch) -> None:
    _patch_semflow_dependencies(monkeypatch)
    config = _build_config(tmp_path)
    config.infer = InferConfig(
        checkpoint_path=tmp_path / "dummy.pt",
        sampler="heun",
        num_inference_steps=4,
    )
    adapter = build_method_adapter(config, build_cpu_execution_context())
    seen_timesteps: list[int] = []

    def _predict_velocity(
        state: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        seen_timesteps.append(int(timesteps[0].item()))
        return torch.zeros_like(state)

    monkeypatch.setattr(adapter.model, "forward", _predict_velocity)
    adapter.infer({"semantic_map": torch.zeros(1, 4, 64, 64)})

    assert seen_timesteps == [1000, 750, 750, 500, 500, 250, 250, 0]
