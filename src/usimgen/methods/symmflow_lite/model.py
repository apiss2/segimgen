import json
from importlib.resources import files
from pathlib import Path

import torch
from diffusers import UNet2DConditionModel, UNet2DModel
from torch import nn

_ASSET_ROOT = files("usimgen.assets")
_DEFAULT_SD_UNET_CONFIG_RESOURCE = _ASSET_ROOT.joinpath("symmflow", "sd_unet_config.json")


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


def _resolve_attention_head_dim(conditioned_config: dict[str, object]) -> int:
    block_out_channels = tuple(int(value) for value in conditioned_config["block_out_channels"])
    attention_heads = conditioned_config.get("attention_head_dim", 8)

    if isinstance(attention_heads, list):
        if len(attention_heads) != len(block_out_channels):
            raise ValueError("attention_head_dim length must match block_out_channels")

        head_dims = []
        for channels, heads in zip(block_out_channels, attention_heads, strict=True):
            resolved_heads = int(heads)
            if resolved_heads <= 0 or channels % resolved_heads != 0:
                raise ValueError(
                    "SymmFlow Lite requires block_out_channels to be divisible by"
                    " attention head counts."
                )
            head_dims.append(channels // resolved_heads)

        if len(set(head_dims)) != 1:
            raise ValueError(
                "SymmFlow Lite requires a consistent attention head dimension"
                " across all attention blocks."
            )
        return head_dims[0]

    resolved_heads = int(attention_heads)
    if resolved_heads <= 0 or block_out_channels[0] % resolved_heads != 0:
        raise ValueError(
            "SymmFlow Lite requires the first block_out_channels entry to be divisible"
            " by attention_head_dim."
        )
    return block_out_channels[0] // resolved_heads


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


class SymmFlowUNet(nn.Module):
    def __init__(
        self,
        state_channels: int,
        sample_size: int,
        unet_config_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        conditioned_config = _load_unet_config(unet_config_path)
        attention_head_dim = _resolve_attention_head_dim(conditioned_config)

        lite_config = {
            "sample_size": sample_size,
            "in_channels": state_channels,
            "out_channels": state_channels,
            "center_input_sample": bool(conditioned_config.get("center_input_sample", False)),
            "freq_shift": int(conditioned_config.get("freq_shift", 0)),
            "flip_sin_to_cos": bool(conditioned_config.get("flip_sin_to_cos", True)),
            "down_block_types": tuple(
                "AttnDownBlock2D" if block == "CrossAttnDownBlock2D" else block
                for block in conditioned_config["down_block_types"]
            ),
            "up_block_types": tuple(
                "AttnUpBlock2D" if block == "CrossAttnUpBlock2D" else block
                for block in conditioned_config["up_block_types"]
            ),
            "block_out_channels": tuple(
                int(value) for value in conditioned_config["block_out_channels"]
            ),
            "layers_per_block": int(conditioned_config.get("layers_per_block", 2)),
            "mid_block_scale_factor": float(conditioned_config.get("mid_block_scale_factor", 1.0)),
            "downsample_padding": int(conditioned_config.get("downsample_padding", 1)),
            "act_fn": str(conditioned_config.get("act_fn", "silu")),
            "attention_head_dim": attention_head_dim,
            "norm_num_groups": int(conditioned_config.get("norm_num_groups", 32)),
            "norm_eps": float(conditioned_config.get("norm_eps", 1e-5)),
            "add_attention": True,
        }

        self.unet = UNet2DModel(**lite_config)

        if state_channels != int(self.unet.conv_in.in_channels):
            raise ValueError(
                "SymmFlow Lite UNet expects "
                f"{self.unet.conv_in.in_channels} state channels, got {state_channels}."
            )

    def forward(
        self,
        state_t: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        return self.unet(
            sample=state_t,
            timestep=timesteps,
            return_dict=True,
        ).sample
