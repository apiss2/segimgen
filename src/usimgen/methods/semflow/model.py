import torch
from diffusers import UNet2DConditionModel
from torch import nn


def _optional_pretrained_kwargs(
    *,
    subfolder: str | None,
    revision: str | None,
) -> dict[str, str]:
    kwargs: dict[str, str] = {}
    if subfolder:
        kwargs["subfolder"] = subfolder
    if revision:
        kwargs["revision"] = revision
    return kwargs


def _uses_cross_attention(unet: UNet2DConditionModel) -> bool:
    block_types = [
        *unet.config.down_block_types,
        *unet.config.up_block_types,
        str(unet.config.mid_block_type),
    ]
    return any("CrossAttn" in str(block_type) for block_type in block_types)


def _resolve_cross_attention_dim(unet: UNet2DConditionModel) -> int:
    raw_dim = unet.config.cross_attention_dim
    if isinstance(raw_dim, int):
        return raw_dim
    if isinstance(raw_dim, list | tuple):
        dimensions = {int(item) for item in raw_dim}
        if len(dimensions) == 1:
            return dimensions.pop()
    raise ValueError("U-Netのcross_attention_dimを解決できません")


def _load_null_context(
    *,
    source: str,
    tokenizer_subfolder: str,
    text_encoder_subfolder: str,
    revision: str | None,
) -> torch.Tensor:
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(
        source,
        **_optional_pretrained_kwargs(
            subfolder=tokenizer_subfolder,
            revision=revision,
        ),
    )
    text_encoder = CLIPTextModel.from_pretrained(
        source,
        **_optional_pretrained_kwargs(
            subfolder=text_encoder_subfolder,
            revision=revision,
        ),
    )
    text_encoder.requires_grad_(False)
    text_encoder.eval()
    tokens = tokenizer(
        "",
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    encoder_kwargs: dict[str, torch.Tensor] = {"input_ids": tokens.input_ids}
    with torch.inference_mode():
        context = text_encoder(**encoder_kwargs).last_hidden_state
    return context.detach().to(dtype=torch.float32)


class SemFlowUNet(nn.Module):
    def __init__(
        self,
        *,
        pretrained_model_name_or_path: str,
        latent_channels: int,
        unet_subfolder: str | None = "unet",
        tokenizer_subfolder: str = "tokenizer",
        text_encoder_subfolder: str = "text_encoder",
        pretrained_model_revision: str | None = None,
    ) -> None:
        super().__init__()
        if not pretrained_model_name_or_path.strip():
            raise ValueError("SemFlowの事前学習済みモデル取得元を指定してください")

        self.unet = UNet2DConditionModel.from_pretrained(
            pretrained_model_name_or_path,
            **_optional_pretrained_kwargs(
                subfolder=unet_subfolder,
                revision=pretrained_model_revision,
            ),
        )
        if int(self.unet.config.in_channels) != latent_channels:
            raise ValueError(
                "U-Netの入力チャンネル数がVAE潜在チャンネル数と一致しません: "
                f"UNet={self.unet.config.in_channels}, VAE={latent_channels}"
            )
        if int(self.unet.config.out_channels) != latent_channels:
            raise ValueError(
                "U-Netの出力チャンネル数がVAE潜在チャンネル数と一致しません: "
                f"UNet={self.unet.config.out_channels}, VAE={latent_channels}"
            )

        if _uses_cross_attention(self.unet):
            null_context = _load_null_context(
                source=pretrained_model_name_or_path,
                tokenizer_subfolder=tokenizer_subfolder,
                text_encoder_subfolder=text_encoder_subfolder,
                revision=pretrained_model_revision,
            )
            expected_dim = _resolve_cross_attention_dim(self.unet)
            if null_context.shape[-1] != expected_dim:
                raise ValueError(
                    "null contextの次元がU-Netのcross_attention_dimと一致しません: "
                    f"context={null_context.shape[-1]}, UNet={expected_dim}"
                )
        else:
            null_context = torch.empty(1, 0, 0, dtype=torch.float32)
        self.register_buffer("null_context", null_context, persistent=True)

    def _context_for(self, latent: torch.Tensor) -> torch.Tensor | None:
        if self.null_context.shape[1] == 0:
            return None
        return self.null_context.to(device=latent.device, dtype=latent.dtype).expand(
            latent.shape[0], -1, -1
        )

    def forward(
        self,
        state_t: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        if state_t.ndim != 4:
            raise ValueError("入力潜在変数は4次元テンソルである必要があります")
        if timesteps.ndim != 1:
            raise ValueError("時刻はバッチ次元のみを持つ1次元テンソルである必要があります")
        if state_t.shape[0] != timesteps.shape[0]:
            raise ValueError("入力潜在変数と時刻のバッチ数は一致する必要があります")

        return self.unet(
            sample=state_t,
            timestep=timesteps,
            encoder_hidden_states=self._context_for(state_t),
            return_dict=True,
        ).sample
