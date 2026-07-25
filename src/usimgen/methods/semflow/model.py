import torch
import torch.nn.functional as F
from diffusers import UNet2DConditionModel
from torch import nn


class SemFlowConditionEncoder(nn.Module):
    def __init__(
        self,
        cond_channels: int,
        model_channels: int,
        latent_channels: int,
        cross_attention_dim: int,
        context_tokens: int,
    ) -> None:
        super().__init__()
        hidden = max(model_channels, 16)
        side = max(int(context_tokens**0.5), 1)
        self.context_hw = (side, side)
        self.layers = nn.Sequential(
            nn.Conv2d(cond_channels, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, latent_channels, kernel_size=1),
        )
        self.context_proj = nn.Linear(cond_channels, cross_attention_dim, bias=False)

    def forward(
        self,
        semantic_map: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        resized = F.interpolate(semantic_map, size=target_hw, mode="nearest")
        hint = self.layers(resized)

        pooled = F.adaptive_avg_pool2d(resized, output_size=self.context_hw)
        tokens = pooled.flatten(2).transpose(1, 2)
        context = self.context_proj(tokens)
        return hint, context


class SemFlowUNet(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        cond_channels: int,
        model_channels: int,
        sample_size: int,
        cross_attention_dim: int = 128,
        context_tokens: int = 16,
    ) -> None:
        super().__init__()
        channel_scale = max(model_channels, 16)
        self.unet = UNet2DConditionModel(
            sample_size=sample_size,
            in_channels=latent_channels,
            out_channels=latent_channels,
            layers_per_block=2,
            block_out_channels=(channel_scale, channel_scale * 2, channel_scale * 4),
            down_block_types=(
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "DownBlock2D",
            ),
            up_block_types=(
                "UpBlock2D",
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
            ),
            cross_attention_dim=cross_attention_dim,
            norm_num_groups=1,
        )
        self.condition_encoder = SemFlowConditionEncoder(
            cond_channels=cond_channels,
            model_channels=model_channels,
            latent_channels=latent_channels,
            cross_attention_dim=cross_attention_dim,
            context_tokens=context_tokens,
        )
        self.condition_scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        state_t: torch.Tensor,
        timesteps: torch.Tensor,
        semantic_map: torch.Tensor,
    ) -> torch.Tensor:
        target_hw = (state_t.shape[2], state_t.shape[3])
        cond_residual, context = self.condition_encoder(semantic_map, target_hw)
        return self.unet(
            sample=state_t + cond_residual * self.condition_scale,
            timestep=timesteps,
            encoder_hidden_states=context,
            return_dict=True,
        ).sample
