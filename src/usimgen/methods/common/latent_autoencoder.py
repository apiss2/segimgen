import torch
from diffusers import AutoencoderKL
from torch import nn

from usimgen.core.execution import ExecutionContext
from usimgen.utils.image_channels import convert_tensor_image_channels, validate_image_channels


class LatentAutoencoder(nn.Module):
    def __init__(
        self,
        pretrained_model_name_or_path: str,
        subfolder: str | None = None,
        freeze: bool = True,
        image_channels: int = 3,
    ) -> None:
        super().__init__()
        self.image_channels = validate_image_channels(image_channels)
        kwargs: dict[str, str] = {}
        if subfolder is not None and len(subfolder) > 0:
            kwargs["subfolder"] = subfolder
        self.vae = AutoencoderKL.from_pretrained(pretrained_model_name_or_path, **kwargs)
        try:
            self.scaling_factor = float(self.vae.config.scaling_factor)
        except AttributeError as exc:
            raise ValueError("VAE config must define 'scaling_factor'.") from exc

        try:
            self._latent_channels = int(self.vae.config.latent_channels)
        except AttributeError as exc:
            raise ValueError("VAE config must define 'latent_channels'.") from exc

        if freeze:
            self.vae.requires_grad_(False)

    def _encode_distribution(self, image: torch.Tensor):
        image_for_vae = convert_tensor_image_channels(image, 3)
        return self.vae.encode(image_for_vae).latent_dist

    def encode(
        self,
        image: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return self.encode_sample(image, generator=generator)

    def encode_sample(
        self,
        image: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        posterior = self._encode_distribution(image)
        if generator is None:
            sample = posterior.sample()
        else:
            sample = posterior.sample(generator=generator)
        return sample * self.scaling_factor

    def encode_mode(self, image: torch.Tensor) -> torch.Tensor:
        posterior = self._encode_distribution(image)
        return posterior.mode() * self.scaling_factor

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        decoded = self.vae.decode(latent / self.scaling_factor).sample
        return convert_tensor_image_channels(decoded, self.image_channels)

    @property
    def latent_channels(self) -> int:
        return self._latent_channels

    @property
    def spatial_scale_factor(self) -> int:
        block_out_channels = getattr(self.vae.config, "block_out_channels", None)
        if not isinstance(block_out_channels, list | tuple) or not block_out_channels:
            raise ValueError("VAE configから空間縮小率を取得できません")
        return 2 ** (len(block_out_channels) - 1)


def build_latent_autoencoder(
    *,
    context: ExecutionContext,
    source: str,
    subfolder: str | None = None,
    freeze: bool = True,
    image_channels: int = 3,
) -> LatentAutoencoder:
    """共通設定からVAEを構築し、実行環境のデバイスへ配置する。"""
    return LatentAutoencoder(
        pretrained_model_name_or_path=source,
        subfolder=subfolder,
        freeze=freeze,
        image_channels=image_channels,
    ).to(context.device)
