import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from diffusers import ControlNetModel, UNet2DConditionModel
from torch import nn

from usimgen.core.serialization import load_model_artifact


def _normalize_metadata(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in sorted(value.items(), key=lambda pair: str(pair[0])):
            normalized_key = str(key)
            if normalized_key == "_use_default_values" and isinstance(item, list | tuple):
                normalized[normalized_key] = sorted(_normalize_metadata(entry) for entry in item)
            else:
                normalized[normalized_key] = _normalize_metadata(item)
        return normalized
    if isinstance(value, list | tuple):
        return [_normalize_metadata(item) for item in value]
    if isinstance(value, set):
        return sorted(_normalize_metadata(item) for item in value)
    if hasattr(value, "item"):
        return _normalize_metadata(value.item())
    return str(value)


def _fingerprint_metadata(metadata: Mapping[str, Any]) -> str:
    payload = json.dumps(
        _normalize_metadata(metadata),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fingerprint_tensor(tensor: torch.Tensor) -> str:
    normalized = tensor.detach().cpu().to(dtype=torch.float32).contiguous()
    return hashlib.sha256(normalized.numpy().tobytes()).hexdigest()


def _normalize_source(source: str) -> str:
    path = Path(source)
    if path.exists():
        return str(path.resolve())
    return source


def _optional_pretrained_kwargs(
    *,
    subfolder: str | None = None,
    revision: str | None = None,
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
    raise ValueError(
        "基底UNetのcross_attention_dimは単一の固定コンテキスト次元として解釈できません"
    )


def _validate_sample_size(unet: UNet2DConditionModel, expected_sample_size: int) -> None:
    raw_sample_size = unet.config.sample_size
    if isinstance(raw_sample_size, int):
        actual_size = (raw_sample_size, raw_sample_size)
    elif isinstance(raw_sample_size, list | tuple) and len(raw_sample_size) == 2:
        actual_size = (int(raw_sample_size[0]), int(raw_sample_size[1]))
    else:
        raise ValueError("基底UNetのsample_sizeを潜在変数解像度として解釈できません")

    expected_size = (expected_sample_size, expected_sample_size)
    if actual_size != expected_size:
        raise ValueError(
            "基底UNetの潜在変数解像度が設定と一致しません: "
            f"UNet={actual_size}, 設定={expected_size}"
        )


def _load_artifact_context(path: str | Path) -> tuple[torch.Tensor, dict[str, Any]]:
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise ValueError(f"固定コンテキスト成果物が見つかりません: {artifact_path}")

    payload = load_model_artifact(artifact_path)
    if isinstance(payload, torch.Tensor):
        fixed_context = payload
    elif isinstance(payload, Mapping) and isinstance(payload.get("fixed_context"), torch.Tensor):
        fixed_context = payload["fixed_context"]
    else:
        raise ValueError(
            "固定コンテキスト成果物はテンソル、またはfixed_contextテンソルを持つ辞書が必要です"
        )

    return fixed_context, {
        "method": "artifact",
        "path": str(artifact_path.resolve()),
    }


def _load_stable_diffusion_context(
    *,
    source: str,
    tokenizer_subfolder: str,
    text_encoder_subfolder: str,
    revision: str | None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    try:
        from transformers import CLIPTextModel, CLIPTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Stable Diffusionの固定コンテキスト取得にはtransformersが必要です"
        ) from exc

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
    if "attention_mask" in tokens:
        encoder_kwargs["attention_mask"] = tokens.attention_mask
    with torch.inference_mode():
        fixed_context = text_encoder(**encoder_kwargs).last_hidden_state.detach().cpu()

    return fixed_context, {
        "method": "stable_diffusion",
        "source": _normalize_source(source),
        "tokenizer_subfolder": tokenizer_subfolder,
        "text_encoder_subfolder": text_encoder_subfolder,
        "revision": revision,
        "prompt": "",
    }


class MaskOnlyControlNet(nn.Module):
    def __init__(
        self,
        *,
        base_unet_pretrained_model_name_or_path: str,
        base_unet_subfolder: str | None,
        base_unet_revision: str | None,
        base_unet_sample_size_override: int | None = None,
        fixed_context_source: str,
        fixed_context_path: str | Path | None,
        context_pretrained_model_name_or_path: str | None,
        tokenizer_subfolder: str,
        text_encoder_subfolder: str,
        context_revision: str | None,
        latent_channels: int,
        cond_channels: int,
        sample_size: int,
        conditioning_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if not base_unet_pretrained_model_name_or_path.strip():
            raise ValueError("事前学習済み基底UNetの取得元を指定してください")

        self.num_classes = int(cond_channels)
        self.conditioning_scale = float(conditioning_scale)
        self.base_unet = UNet2DConditionModel.from_pretrained(
            base_unet_pretrained_model_name_or_path,
            **_optional_pretrained_kwargs(
                subfolder=base_unet_subfolder,
                revision=base_unet_revision,
            ),
        )
        if base_unet_sample_size_override is not None:
            self.base_unet.config.sample_size = int(base_unet_sample_size_override)
        self._validate_base_unet(
            latent_channels=latent_channels,
            sample_size=sample_size,
        )

        fixed_context, context_metadata = self._load_fixed_context(
            fixed_context_source=fixed_context_source,
            fixed_context_path=fixed_context_path,
            context_pretrained_model_name_or_path=context_pretrained_model_name_or_path,
            base_unet_pretrained_model_name_or_path=base_unet_pretrained_model_name_or_path,
            tokenizer_subfolder=tokenizer_subfolder,
            text_encoder_subfolder=text_encoder_subfolder,
            context_revision=context_revision,
        )
        self._validate_fixed_context(fixed_context)
        self.register_buffer("fixed_context", fixed_context.detach().cpu())

        self.base_unet.requires_grad_(False)
        self.base_unet.eval()
        self.controlnet = ControlNetModel.from_unet(
            self.base_unet,
            conditioning_channels=self.num_classes,
        )

        unet_config = _normalize_metadata(dict(self.base_unet.config))
        context_metadata = {
            **context_metadata,
            "shape": list(fixed_context.shape),
            "dtype": str(fixed_context.dtype),
            "fingerprint": _fingerprint_tensor(fixed_context),
        }
        self.base_unet_metadata: dict[str, Any] = {
            "source": _normalize_source(base_unet_pretrained_model_name_or_path),
            "subfolder": base_unet_subfolder,
            "revision": base_unet_revision,
            "config": unet_config,
            "config_fingerprint": _fingerprint_metadata(unet_config),
            "fixed_context": context_metadata,
        }

    def _validate_base_unet(self, *, latent_channels: int, sample_size: int) -> None:
        if int(self.base_unet.config.in_channels) != latent_channels:
            raise ValueError(
                "基底UNetの入力チャンネル数がVAE潜在チャンネル数と一致しません: "
                f"UNet={self.base_unet.config.in_channels}, VAE={latent_channels}"
            )
        if int(self.base_unet.config.out_channels) != latent_channels:
            raise ValueError(
                "基底UNetの出力チャンネル数がVAE潜在チャンネル数と一致しません: "
                f"UNet={self.base_unet.config.out_channels}, VAE={latent_channels}"
            )
        _validate_sample_size(self.base_unet, sample_size)

    def _load_fixed_context(
        self,
        *,
        fixed_context_source: str,
        fixed_context_path: str | Path | None,
        context_pretrained_model_name_or_path: str | None,
        base_unet_pretrained_model_name_or_path: str,
        tokenizer_subfolder: str,
        text_encoder_subfolder: str,
        context_revision: str | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if not _uses_cross_attention(self.base_unet):
            if fixed_context_source != "none":
                raise ValueError(
                    "クロスアテンションを使用しない基底UNetでは固定コンテキスト取得方法を"
                    "noneにしてください"
                )
            return torch.empty(1, 0, 0), {"method": "none"}

        if fixed_context_source == "artifact":
            if fixed_context_path is None or not str(fixed_context_path):
                raise ValueError("artifact方式では固定コンテキスト成果物のパスが必要です")
            return _load_artifact_context(fixed_context_path)

        if fixed_context_source == "stable_diffusion":
            context_source = (
                context_pretrained_model_name_or_path or base_unet_pretrained_model_name_or_path
            )
            return _load_stable_diffusion_context(
                source=context_source,
                tokenizer_subfolder=tokenizer_subfolder,
                text_encoder_subfolder=text_encoder_subfolder,
                revision=context_revision,
            )

        if fixed_context_source == "none":
            raise ValueError("クロスアテンションを使用する基底UNetには固定コンテキストが必要です")
        raise ValueError("固定コンテキスト取得方法はstable_diffusion、artifact、noneのいずれかです")

    def _validate_fixed_context(self, fixed_context: torch.Tensor) -> None:
        if not _uses_cross_attention(self.base_unet):
            return
        if fixed_context.ndim != 3 or fixed_context.shape[0] != 1:
            raise ValueError("固定コンテキストは形状[1, token数, 次元数]である必要があります")
        if fixed_context.shape[1] == 0:
            raise ValueError("固定コンテキストのtoken数は1以上である必要があります")
        expected_dim = _resolve_cross_attention_dim(self.base_unet)
        if fixed_context.shape[2] != expected_dim:
            raise ValueError(
                "固定コンテキスト次元が基底UNetのcross_attention_dimと一致しません: "
                f"context={fixed_context.shape[2]}, UNet={expected_dim}"
            )
        if not torch.is_floating_point(fixed_context):
            raise ValueError("固定コンテキストは浮動小数点テンソルである必要があります")
        if not torch.isfinite(fixed_context).all():
            raise ValueError("固定コンテキストには有限値だけを保存してください")

    def train(self, mode: bool = True) -> "MaskOnlyControlNet":
        super().train(mode)
        self.base_unet.eval()
        return self

    def _context_for(self, latent: torch.Tensor) -> torch.Tensor | None:
        if not _uses_cross_attention(self.base_unet):
            return None
        return self.fixed_context.to(
            device=latent.device,
            dtype=latent.dtype,
        ).expand(latent.shape[0], -1, -1)

    def forward(
        self,
        latent: torch.Tensor,
        timesteps: torch.Tensor,
        semantic_map: torch.Tensor,
    ) -> torch.Tensor:
        if latent.ndim != 4:
            raise ValueError("入力潜在変数は4次元テンソルである必要があります")
        if semantic_map.ndim != 4:
            raise ValueError("セマンティックマップは4次元テンソルである必要があります")
        if timesteps.ndim != 1:
            raise ValueError("時刻はバッチ次元のみを持つ1次元テンソルである必要があります")

        batch_size = latent.shape[0]
        if semantic_map.shape[0] != batch_size or timesteps.shape[0] != batch_size:
            raise ValueError(
                "入力潜在変数、セマンティックマップ、時刻のバッチ数は一致する必要があります"
            )
        if semantic_map.shape[1] != self.num_classes:
            raise ValueError(
                "セマンティックマップのチャンネル数は設定されたクラス数と一致する必要があります"
            )

        fixed_context = self._context_for(latent)
        control_output = self.controlnet(
            sample=latent,
            timestep=timesteps,
            encoder_hidden_states=fixed_context,
            controlnet_cond=semantic_map,
            conditioning_scale=self.conditioning_scale,
            return_dict=True,
        )

        return self.base_unet(
            sample=latent,
            timestep=timesteps,
            encoder_hidden_states=fixed_context,
            down_block_additional_residuals=control_output.down_block_res_samples,
            mid_block_additional_residual=control_output.mid_block_res_sample,
            return_dict=True,
        ).sample
