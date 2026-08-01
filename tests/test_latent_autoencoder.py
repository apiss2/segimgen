from types import SimpleNamespace

import pytest
import torch

from tests.execution_helpers import build_cpu_execution_context
from usimgen.methods.common import latent_autoencoder
from usimgen.methods.common.latent_autoencoder import (
    LatentAutoencoder,
    build_latent_autoencoder,
)


class _DummyVAE:
    def __init__(self, *, config: SimpleNamespace) -> None:
        self.config = config
        self.frozen = None

    def requires_grad_(self, flag: bool):
        self.frozen = flag
        return self

    def encode(self, image: torch.Tensor):
        del image
        raise NotImplementedError

    def decode(self, latent: torch.Tensor):
        del latent
        raise NotImplementedError


class _RoundTripDummyVAE(_DummyVAE):
    def __init__(self) -> None:
        super().__init__(config=SimpleNamespace(scaling_factor=1.0, latent_channels=4))
        self.last_encoded_shape: tuple[int, ...] | None = None
        self.last_generator: torch.Generator | None = None

    def encode(self, image: torch.Tensor):
        self.last_encoded_shape = tuple(image.shape)
        latent = torch.zeros(
            (
                image.shape[0],
                4,
                max(image.shape[2] // 8, 1),
                max(image.shape[3] // 8, 1),
            )
        )

        def _sample(*, generator: torch.Generator | None = None) -> torch.Tensor:
            self.last_generator = generator
            return latent

        return SimpleNamespace(latent_dist=SimpleNamespace(sample=_sample))

    def decode(self, latent: torch.Tensor):
        sample = torch.stack(
            [
                torch.full_like(latent[:, :1, :, :], 0.2),
                torch.full_like(latent[:, :1, :, :], 0.4),
                torch.full_like(latent[:, :1, :, :], 0.6),
            ],
            dim=1,
        ).squeeze(2)
        return SimpleNamespace(sample=sample)


def test_latent_autoencoder_reads_required_config_fields(monkeypatch) -> None:
    def _from_pretrained(*args, **kwargs):
        del args, kwargs
        return _DummyVAE(config=SimpleNamespace(scaling_factor=0.5, latent_channels=8))

    monkeypatch.setattr(
        "usimgen.methods.common.latent_autoencoder.AutoencoderKL.from_pretrained",
        _from_pretrained,
    )

    module = LatentAutoencoder(pretrained_model_name_or_path="dummy", freeze=True)
    assert module.scaling_factor == 0.5
    assert module.latent_channels == 8


def test_latent_autoencoder_reads_spatial_scale_factor(monkeypatch) -> None:
    def _from_pretrained(*args, **kwargs):
        del args, kwargs
        return _DummyVAE(
            config=SimpleNamespace(
                scaling_factor=0.5,
                latent_channels=4,
                block_out_channels=(128, 256, 512, 512),
            )
        )

    monkeypatch.setattr(
        "usimgen.methods.common.latent_autoencoder.AutoencoderKL.from_pretrained",
        _from_pretrained,
    )

    module = LatentAutoencoder(pretrained_model_name_or_path="dummy")

    assert module.spatial_scale_factor == 8


def test_latent_autoencoder_rejects_missing_spatial_scale_factor(monkeypatch) -> None:
    def _from_pretrained(*args, **kwargs):
        del args, kwargs
        return _DummyVAE(config=SimpleNamespace(scaling_factor=0.5, latent_channels=4))

    monkeypatch.setattr(
        "usimgen.methods.common.latent_autoencoder.AutoencoderKL.from_pretrained",
        _from_pretrained,
    )

    module = LatentAutoencoder(pretrained_model_name_or_path="dummy")

    with pytest.raises(ValueError, match="空間縮小率"):
        _ = module.spatial_scale_factor


def test_build_latent_autoencoder_forwards_settings_and_places_on_context_device(
    monkeypatch,
) -> None:
    observed: dict[str, object] = {}

    class _FactoryDummy:
        def __init__(self, **kwargs) -> None:
            observed["settings"] = kwargs

        def to(self, device: torch.device):
            observed["device"] = device
            return self

    monkeypatch.setattr(latent_autoencoder, "LatentAutoencoder", _FactoryDummy)
    context = build_cpu_execution_context()

    module = build_latent_autoencoder(
        context=context,
        source="vae-source",
        subfolder="vae",
        freeze=False,
        image_channels=1,
    )

    assert isinstance(module, _FactoryDummy)
    assert observed == {
        "settings": {
            "pretrained_model_name_or_path": "vae-source",
            "subfolder": "vae",
            "freeze": False,
            "image_channels": 1,
        },
        "device": torch.device("cpu"),
    }


def test_latent_autoencoder_raises_when_scaling_factor_missing(monkeypatch) -> None:
    def _from_pretrained(*args, **kwargs):
        del args, kwargs
        return _DummyVAE(config=SimpleNamespace(latent_channels=4))

    monkeypatch.setattr(
        "usimgen.methods.common.latent_autoencoder.AutoencoderKL.from_pretrained",
        _from_pretrained,
    )

    with pytest.raises(ValueError, match="scaling_factor"):
        LatentAutoencoder(pretrained_model_name_or_path="dummy", freeze=False)


def test_latent_autoencoder_raises_when_latent_channels_missing(monkeypatch) -> None:
    def _from_pretrained(*args, **kwargs):
        del args, kwargs
        return _DummyVAE(config=SimpleNamespace(scaling_factor=0.5))

    monkeypatch.setattr(
        "usimgen.methods.common.latent_autoencoder.AutoencoderKL.from_pretrained",
        _from_pretrained,
    )

    with pytest.raises(ValueError, match="latent_channels"):
        LatentAutoencoder(pretrained_model_name_or_path="dummy", freeze=False)


def test_latent_autoencoder_converts_grayscale_to_and_from_rgb(monkeypatch) -> None:
    dummy_vae = _RoundTripDummyVAE()

    def _from_pretrained(*args, **kwargs):
        del args, kwargs
        return dummy_vae

    monkeypatch.setattr(
        "usimgen.methods.common.latent_autoencoder.AutoencoderKL.from_pretrained",
        _from_pretrained,
    )

    module = LatentAutoencoder(
        pretrained_model_name_or_path="dummy",
        freeze=True,
        image_channels=1,
    )

    generator = torch.Generator(device="cpu").manual_seed(123)
    latent = module.encode(
        torch.zeros((2, 1, 16, 16), dtype=torch.float32),
        generator=generator,
    )
    decoded = module.decode(latent)

    assert dummy_vae.last_encoded_shape == (2, 3, 16, 16)
    assert dummy_vae.last_generator is generator
    assert decoded.shape == (2, 1, 2, 2)
