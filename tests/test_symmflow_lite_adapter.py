import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError

from tests.execution_helpers import build_cpu_execution_context
from usimgen.config.schema import (
    DataConfig,
    ExperimentConfig,
    SymmFlowLiteMethodConfig,
    TrainConfig,
)
from usimgen.core.experiment import build_method_adapter
from usimgen.methods.symmflow_lite import adapter as symmflow_lite_adapter
from usimgen.methods.symmflow_lite import model as symmflow_lite_model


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
        self.encode_calls: list[str] = []

    def _encode_impl(self, image: torch.Tensor) -> torch.Tensor:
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

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        return self.encode_sample(image)

    def encode_sample(
        self,
        image: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        del generator
        self.encode_calls.append("sample")
        return self._encode_impl(image)

    def encode_mode(self, image: torch.Tensor) -> torch.Tensor:
        self.encode_calls.append("mode")
        return self._encode_impl(image)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(latent[:, : self.image_channels, :, :], scale_factor=8, mode="nearest")
        return up.clamp(-1.0, 1.0)

    @property
    def latent_channels(self) -> int:
        return self._latent_channels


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


class _SpySymmFlowLiteUNet(torch.nn.Module):
    def __init__(
        self,
        state_channels: int,
        sample_size: int,
        unet_config_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        del sample_size, unet_config_path
        self.state_channels = state_channels
        self.scale = torch.nn.Parameter(torch.tensor(0.0))
        self.timesteps: list[torch.Tensor] = []

    def forward(self, state_t: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        self.timesteps.append(timesteps.detach().cpu())
        return state_t * self.scale


def _build_config(tmp_path: Path) -> ExperimentConfig:
    unet_config_path = tmp_path / "symmflow_lite_unet_config.json"
    unet_config_path.write_text(
        json.dumps(
            {
                "_class_name": "UNet2DConditionModel",
                "_diffusers_version": "0.10.0.dev0",
                "act_fn": "silu",
                "attention_head_dim": [4, 8, 8],
                "block_out_channels": [32, 64, 64],
                "center_input_sample": False,
                "cross_attention_dim": 64,
                "down_block_types": [
                    "CrossAttnDownBlock2D",
                    "CrossAttnDownBlock2D",
                    "DownBlock2D",
                ],
                "downsample_padding": 1,
                "dual_cross_attention": False,
                "flip_sin_to_cos": True,
                "freq_shift": 0,
                "in_channels": 4,
                "layers_per_block": 1,
                "mid_block_scale_factor": 1,
                "norm_eps": 1e-05,
                "norm_num_groups": 8,
                "num_class_embeds": None,
                "only_cross_attention": False,
                "out_channels": 4,
                "sample_size": 8,
                "up_block_types": [
                    "UpBlock2D",
                    "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D",
                ],
                "use_linear_projection": True,
                "upcast_attention": False,
            }
        )
    )

    return ExperimentConfig(
        experiment_name="test_symmflow_lite",
        method=SymmFlowLiteMethodConfig(
            beta=15.0,
            unet_config_path=unet_config_path,
        ),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=tmp_path,
            image_size=64,
            num_classes=4,
            batch_size=1,
            num_workers=0,
        ),
        train=TrainConfig(max_steps=1, log_every=1, save_every=1, learning_rate=1e-4),
    )


def test_symmflow_lite_default_config_is_packaged() -> None:
    unet_config = symmflow_lite_model._load_unet_config(None)
    assert unet_config["cross_attention_dim"] == 1024
    assert unet_config["block_out_channels"] == [320, 640, 1280, 1280]

    model = symmflow_lite_model.SymmFlowUNet(state_channels=8, sample_size=64)
    assert model.unet.down_blocks[0].attentions[0].heads == 5
    assert model.unet.down_blocks[1].attentions[0].heads == 10
    assert model.unet.down_blocks[2].attentions[0].heads == 20
    assert model.unet.mid_block.attentions[0].heads == 20


def test_symmflow_lite_adapter_train_and_infer_contract(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        symmflow_lite_adapter,
        "build_latent_autoencoder",
        _build_dummy_autoencoder,
    )

    config = _build_config(tmp_path)
    adapter = build_method_adapter(config, build_cpu_execution_context())

    assert adapter.model.unet.__class__.__name__ == "UNet2DModel"
    assert "CrossAttnDownBlock2D" not in adapter.model.unet.config.down_block_types
    assert adapter.model.unet.down_blocks[0].attentions[0].heads == 4
    assert adapter.model.unet.down_blocks[1].attentions[0].heads == 8
    assert adapter.model.unet.down_blocks[2].__class__.__name__ == "DownBlock2D"
    assert adapter.model.unet.mid_block.attentions[0].heads == 8

    batch = {
        "image": torch.randn(1, 3, 64, 64),
        "mask_index": torch.zeros(1, 64, 64, dtype=torch.int64),
        "semantic_map": torch.zeros(1, 4, 64, 64),
    }
    batch["semantic_map"][:, 1, :, :] = 1.0

    metrics = adapter.train_step(batch).metrics
    assert "loss" in metrics
    assert isinstance(metrics["loss"], float)

    initial_noise = torch.zeros(1, 4, 8, 8)
    outputs = adapter.infer(batch, initial_noise=initial_noise)
    generated = outputs["generated_image"]
    assert generated.shape == (1, 3, 64, 64)
    assert generated.dtype == torch.float32


def test_symmflow_lite_adapter_uses_continuous_time_and_mask_mode_encoding(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        symmflow_lite_adapter,
        "build_latent_autoencoder",
        _build_dummy_autoencoder,
    )
    monkeypatch.setattr(symmflow_lite_adapter, "SymmFlowUNet", _SpySymmFlowLiteUNet)

    config = _build_config(tmp_path)
    adapter = build_method_adapter(config, build_cpu_execution_context())

    batch = {
        "image": torch.randn(1, 3, 64, 64),
        "mask_index": torch.zeros(1, 64, 64, dtype=torch.int64),
        "semantic_map": torch.zeros(1, 4, 64, 64),
    }
    batch["semantic_map"][:, 2, :, :] = 1.0

    adapter.train_step(batch)
    adapter.model.timesteps.clear()
    adapter.infer(batch)

    assert "sample" in adapter.autoencoder.encode_calls
    assert "mode" in adapter.autoencoder.encode_calls
    assert len(adapter.model.timesteps) == 20
    for timesteps in adapter.model.timesteps:
        assert torch.is_floating_point(timesteps)
        assert torch.all(timesteps >= 0.0)
        assert torch.all(timesteps <= 1.0)
    inference_times = [float(timesteps[0].item()) for timesteps in adapter.model.timesteps]
    assert inference_times[0] == 0.0
    assert inference_times == sorted(inference_times)
    assert inference_times[-1] < 1.0


def test_symmflow_lite_config_rejects_deprecated_model_channels() -> None:
    with pytest.raises(ValidationError, match="model_channels"):
        SymmFlowLiteMethodConfig(model_channels=64)
