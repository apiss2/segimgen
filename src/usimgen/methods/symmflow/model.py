import json
from importlib.resources import files
from pathlib import Path

import torch
from diffusers import UNet2DConditionModel
from torch import nn

from usimgen.core.serialization import load_model_artifact

_ASSET_ROOT = files("usimgen.assets")
_DEFAULT_SD_UNET_CONFIG_RESOURCE = _ASSET_ROOT.joinpath("symmflow", "sd_unet_config.json")
_DEFAULT_NULL_EMBEDDING_RESOURCE = _ASSET_ROOT.joinpath("symmflow", "sd_emptyembed.pt")


def _resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return Path.cwd() / path


def _load_unet_config(unet_config_path: str | Path | None) -> dict[str, object]:
    if unet_config_path is None:
        with _DEFAULT_SD_UNET_CONFIG_RESOURCE.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    resolved_path = _resolve_path(unet_config_path)
    return UNet2DConditionModel.load_config(str(resolved_path))


def _double_conv_weights(layer: nn.Module) -> nn.Module:
    if not isinstance(layer, nn.Conv2d):
        return layer

    if layer.in_channels == 4:
        layer.in_channels = 8
        layer.weight.data = torch.cat([layer.weight.data, layer.weight.data], dim=1)

    if layer.out_channels == 4:
        layer.out_channels = 8
        layer.weight.data = torch.cat([layer.weight.data, layer.weight.data], dim=0)
        layer.bias.data = torch.cat([layer.bias.data, layer.bias.data], dim=0)

    return layer


def _load_null_embedding(
    null_embedding_path: str | Path | None,
    cross_attention_dim: int,
) -> torch.Tensor:
    if null_embedding_path is None:
        source = _DEFAULT_NULL_EMBEDDING_RESOURCE
        with source.open("rb") as handle:
            loaded = load_model_artifact(handle)
    else:
        source = _resolve_path(null_embedding_path)
        loaded = load_model_artifact(source)

    if not isinstance(loaded, torch.Tensor):
        raise TypeError(f"Null embedding must be a tensor: {source}")

    null_embedding = loaded.detach()
    if null_embedding.ndim == 2:
        null_embedding = null_embedding.unsqueeze(0)
    if null_embedding.ndim != 3:
        raise ValueError(f"Null embedding must have shape [B, T, C] or [T, C]: {source}")
    if int(null_embedding.shape[-1]) != cross_attention_dim:
        raise ValueError(
            "Null embedding dim does not match cross attention dim: "
            f"{null_embedding.shape[-1]} != {cross_attention_dim}"
        )
    return null_embedding.contiguous()


class SymmFlowUNet(nn.Module):
    def __init__(
        self,
        state_channels: int,
        sample_size: int,
        unet_config_path: str | Path | None = None,
        null_embedding_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        unet_config = _load_unet_config(unet_config_path)
        unet_config["sample_size"] = sample_size

        self.unet = UNet2DConditionModel.from_config(unet_config)
        self.unet = self.unet.apply(_double_conv_weights)
        self.cross_attention_dim = int(unet_config["cross_attention_dim"])
        null_context = _load_null_embedding(null_embedding_path, self.cross_attention_dim)
        self.register_buffer(
            "null_context",
            null_context,
            persistent=False,
        )

        if state_channels != int(self.unet.conv_in.in_channels):
            raise ValueError(
                "SymmFlow UNet expects "
                f"{self.unet.conv_in.in_channels} state channels, got {state_channels}."
            )

    def forward(
        self,
        state_t: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        context = self.null_context.expand(state_t.shape[0], -1, -1)
        return self.unet(
            sample=state_t,
            timestep=timesteps,
            encoder_hidden_states=context,
            return_dict=True,
        ).sample
