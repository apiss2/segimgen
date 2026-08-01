import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from usimgen.config.schema import (
    DataConfig,
    ExperimentConfig,
    InferConfig,
    SCPDiffMethodConfig,
    SCPPriorPreparationConfig,
    TrainConfig,
)
from usimgen.methods.scp_diff.prior import (
    SCPPriorAccumulator,
    load_scp_prior,
    save_scp_prior,
)
from usimgen.runners import prepare_scp_prior

_VAE_SOURCE = "dummy/scp-prior-vae"
_VAE_SCALING_FACTOR = 0.5
_LATENT_SHAPE = (2, 2, 2)
_NUM_CLASSES = 2
_MINIMUM_SAMPLE_COUNT = 2
_MINIMUM_VARIANCE = 1e-6


class _ModeOnlyLatentAutoencoder(torch.nn.Module):
    latest: "_ModeOnlyLatentAutoencoder | None" = None

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        subfolder: str | None = None,
        freeze: bool = True,
        image_channels: int = 3,
    ) -> None:
        super().__init__()
        self.pretrained_model_name_or_path = pretrained_model_name_or_path
        self.subfolder = subfolder
        self.freeze = freeze
        self.image_channels = image_channels
        self.scaling_factor = _VAE_SCALING_FACTOR
        self.seen_images: list[torch.Tensor] = []
        self.vae = SimpleNamespace(
            config=SimpleNamespace(
                latent_channels=_LATENT_SHAPE[0],
                scaling_factor=self.scaling_factor,
            )
        )
        type(self).latest = self

    def encode_mode(self, image: torch.Tensor) -> torch.Tensor:
        self.seen_images.append(image.detach().cpu().clone())
        return image[:, : _LATENT_SHAPE[0]]

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        del image
        raise AssertionError("事前分布作成で乱数標本のencodeを使用してはいけません")

    def encode_sample(self, image: torch.Tensor) -> torch.Tensor:
        del image
        raise AssertionError("事前分布作成でencode_sampleを使用してはいけません")

    @property
    def latent_channels(self) -> int:
        return _LATENT_SHAPE[0]


def _known_latents_and_masks() -> tuple[torch.Tensor, torch.Tensor]:
    latents = torch.tensor(
        [
            [
                [[1.0, 2.0], [3.0, 4.0]],
                [[10.0, 20.0], [30.0, 40.0]],
            ],
            [
                [[5.0, 6.0], [7.0, 8.0]],
                [[50.0, 60.0], [70.0, 80.0]],
            ],
        ],
        dtype=torch.float32,
    )
    masks = torch.tensor(
        [
            [[0, 0], [1, 255]],
            [[0, 1], [1, 1]],
        ],
        dtype=torch.int64,
    )
    return latents, masks


def _build_statistics(
    *,
    batch_size: int = 2,
    reverse: bool = False,
    minimum_sample_count: int = _MINIMUM_SAMPLE_COUNT,
):
    latents, masks = _known_latents_and_masks()
    if reverse:
        latents = latents.flip(0)
        masks = masks.flip(0)

    accumulator = SCPPriorAccumulator(
        num_classes=_NUM_CLASSES,
        ignore_index=255,
        minimum_sample_count=minimum_sample_count,
        minimum_variance=_MINIMUM_VARIANCE,
    )
    for start in range(0, latents.shape[0], batch_size):
        accumulator.update(
            latents[start : start + batch_size],
            masks[start : start + batch_size],
        )
    statistics = accumulator.finalize(
        {
            "dataset": "standard_pairs",
            "split": "train",
            "vae": {
                "source": _VAE_SOURCE,
                "subfolder": None,
            },
            "vae_scaling_factor": _VAE_SCALING_FACTOR,
        }
    )
    return statistics


def _arrays(statistics: Any) -> dict[str, np.ndarray]:
    return {name: np.asarray(value) for name, value in statistics.arrays.items()}


def _save_known_prior(
    tmp_path: Path,
    *,
    minimum_sample_count: int = _MINIMUM_SAMPLE_COUNT,
) -> tuple[Path, Any]:
    statistics = _build_statistics(minimum_sample_count=minimum_sample_count)
    base_path = tmp_path / "scp_prior"
    save_scp_prior(statistics, base_path)
    return base_path, statistics


def _load_known_prior(base_path: Path, **overrides):
    expected = {
        "expected_dataset": "standard_pairs",
        "expected_split": "train",
        "expected_num_classes": _NUM_CLASSES,
        "expected_ignore_index": 255,
        "expected_latent_shape": _LATENT_SHAPE,
        "expected_vae_source": _VAE_SOURCE,
        "expected_vae_subfolder": None,
        "expected_vae_scaling_factor": _VAE_SCALING_FACTOR,
        "expected_controlnet_latent_channels": _LATENT_SHAPE[0],
    }
    expected.update(overrides)
    return load_scp_prior(base_path, **expected)


def _build_runner_config(
    tmp_path: Path,
    *,
    augment_enabled: bool = True,
    disable_augmentation: bool = True,
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test_prepare_scp_prior",
        method=SCPDiffMethodConfig(
            base_unet_pretrained_model_name_or_path="dummy/unet",
            base_unet_fixed_context_source="none",
            vae_pretrained_model_name_or_path=_VAE_SOURCE,
        ),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=tmp_path,
            image_size=8,
            num_classes=_NUM_CLASSES,
            ignore_index=255,
            batch_size=2,
            num_workers=0,
            augment_enabled=augment_enabled,
        ),
        train=TrainConfig(train_split="train"),
        infer=InferConfig(checkpoint_path=tmp_path / "controlnet.pt"),
        scp_prior=SCPPriorPreparationConfig(
            output_path=tmp_path / "prepared_prior",
            minimum_sample_count=_MINIMUM_SAMPLE_COUNT,
            minimum_variance=_MINIMUM_VARIANCE,
            batch_size=1,
            disable_augmentation=disable_augmentation,
        ),
    )


def _rewrite_npz(base_path: Path, arrays: dict[str, np.ndarray]) -> None:
    npz_path = base_path.with_suffix(".npz")
    np.savez_compressed(npz_path, **arrays)
    json_path = base_path.with_suffix(".json")
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    metadata["npz_sha256"] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    json_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def test_accumulator_matches_hand_calculated_statistics() -> None:
    statistics = _build_statistics()
    arrays = _arrays(statistics)

    expected_spatial_mean = np.array(
        [
            [[3.0, 4.0], [5.0, 6.0]],
            [[30.0, 40.0], [50.0, 60.0]],
        ]
    )
    expected_spatial_variance = np.array(
        [
            [[4.0, 4.0], [4.0, 4.0]],
            [[400.0, 400.0], [400.0, 400.0]],
        ]
    )
    expected_class_mean = np.array(
        [
            [8.0 / 3.0, 80.0 / 3.0],
            [6.0, 60.0],
        ]
    )
    expected_class_variance = np.array(
        [
            [26.0 / 9.0, 2600.0 / 9.0],
            [3.5, 350.0],
        ]
    )
    expected_joint_count = np.array([[[2, 0], [1, 1]], [[0, 2], [0, 1]]], dtype=np.int64)
    expected_joint_mean = np.array(
        [
            [
                [[3.0, 30.0], [0.0, 0.0]],
                [[2.0, 20.0], [6.0, 60.0]],
            ],
            [
                [[0.0, 0.0], [5.0, 50.0]],
                [[0.0, 0.0], [8.0, 80.0]],
            ],
        ]
    )
    expected_joint_variance = np.array(
        [
            [
                [[4.0, 400.0], [0.0, 0.0]],
                [[0.0, 0.0], [0.0, 0.0]],
            ],
            [
                [[0.0, 0.0], [4.0, 400.0]],
                [[0.0, 0.0], [0.0, 0.0]],
            ],
        ]
    )

    np.testing.assert_allclose(arrays["spatial_mean"], expected_spatial_mean)
    np.testing.assert_allclose(arrays["spatial_variance"], expected_spatial_variance)
    np.testing.assert_array_equal(arrays["category_count"], np.array([3, 4], dtype=np.int64))
    np.testing.assert_allclose(arrays["category_mean"], expected_class_mean)
    np.testing.assert_allclose(arrays["category_variance"], expected_class_variance)
    np.testing.assert_array_equal(arrays["joint_count"], expected_joint_count)

    valid_joint = np.broadcast_to(
        expected_joint_count[:, :, :, None] > 0,
        expected_joint_mean.shape,
    )
    np.testing.assert_allclose(
        arrays["joint_mean"][valid_joint],
        expected_joint_mean[valid_joint],
    )
    np.testing.assert_allclose(
        arrays["joint_variance"][valid_joint],
        expected_joint_variance[valid_joint],
    )


def test_accumulator_is_independent_of_batch_size_and_reference_order() -> None:
    baseline = _arrays(_build_statistics(batch_size=1))

    for statistics in [
        _build_statistics(batch_size=2),
        _build_statistics(batch_size=1, reverse=True),
        _build_statistics(batch_size=2, reverse=True),
    ]:
        actual = _arrays(statistics)
        assert actual.keys() == baseline.keys()
        for name, expected in baseline.items():
            if np.issubdtype(expected.dtype, np.floating):
                np.testing.assert_allclose(actual[name], expected, rtol=1e-6, atol=1e-6)
            else:
                np.testing.assert_array_equal(actual[name], expected)


def test_ignore_index_is_excluded_from_class_and_joint_statistics() -> None:
    baseline = _arrays(_build_statistics())
    latents, masks = _known_latents_and_masks()
    latents[0, :, 1, 1] = torch.tensor([1_000_000.0, -1_000_000.0])

    accumulator = SCPPriorAccumulator(
        num_classes=_NUM_CLASSES,
        ignore_index=255,
        minimum_sample_count=_MINIMUM_SAMPLE_COUNT,
        minimum_variance=_MINIMUM_VARIANCE,
    )
    accumulator.update(latents, masks)
    actual = _arrays(accumulator.finalize())

    for name in [
        "category_mean",
        "category_variance",
        "category_count",
        "joint_mean",
        "joint_variance",
        "joint_count",
    ]:
        np.testing.assert_allclose(actual[name], baseline[name])

    assert actual["spatial_mean"][0, 1, 1] != baseline["spatial_mean"][0, 1, 1]


def test_runner_uses_encode_mode_and_disables_augmentation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    latents, masks = _known_latents_and_masks()
    images = torch.cat(
        [latents, torch.zeros((latents.shape[0], 1, 2, 2), dtype=latents.dtype)],
        dim=1,
    )
    dataloader_call: dict[str, object] = {}

    def _build_dataloader(config, split: str, **kwargs):
        dataloader_call.update(config=config, split=split, **kwargs)
        return [{"image": images, "mask_index": masks}]

    _ModeOnlyLatentAutoencoder.latest = None
    monkeypatch.setattr(prepare_scp_prior, "build_dataloader", _build_dataloader)
    monkeypatch.setattr(
        prepare_scp_prior,
        "LatentAutoencoder",
        _ModeOnlyLatentAutoencoder,
    )
    monkeypatch.setattr(prepare_scp_prior.torch.cuda, "is_available", lambda: False)
    config = _build_runner_config(tmp_path)

    statistics = prepare_scp_prior.run_prepare_scp_prior(config)

    assert config.data.augment_enabled is True
    prepared_config = dataloader_call["config"]
    assert isinstance(prepared_config, ExperimentConfig)
    assert prepared_config.data.augment_enabled is False
    assert dataloader_call["split"] == "train"
    assert dataloader_call["batch_size_override"] == 1
    assert dataloader_call["shuffle_override"] is False
    assert dataloader_call["drop_last_override"] is False

    autoencoder = _ModeOnlyLatentAutoencoder.latest
    assert autoencoder is not None
    assert autoencoder.pretrained_model_name_or_path == _VAE_SOURCE
    assert autoencoder.subfolder is None
    assert autoencoder.freeze is True
    assert len(autoencoder.seen_images) == 1
    assert statistics.metadata["image_count"] == 2
    assert statistics.metadata["split"] == "train"

    base_path = config.scp_prior.output_path
    assert base_path.with_suffix(".npz").is_file()
    assert base_path.with_suffix(".json").is_file()
    loaded = _load_known_prior(base_path)
    for name, expected in _arrays(_build_statistics()).items():
        np.testing.assert_allclose(_arrays(loaded)[name], expected)


def test_runner_rejects_enabled_augmentation_without_explicit_disable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _build_runner_config(
        tmp_path,
        augment_enabled=True,
        disable_augmentation=False,
    )

    def _unexpected_dataloader(*args, **kwargs):
        del args, kwargs
        raise AssertionError("画像拡張の検証前にデータローダーを構築してはいけません")

    monkeypatch.setattr(prepare_scp_prior, "build_dataloader", _unexpected_dataloader)

    with pytest.raises(ValueError, match="画像拡張"):
        prepare_scp_prior.run_prepare_scp_prior(config)


def test_save_and_load_roundtrip_without_pickle(tmp_path: Path) -> None:
    base_path, expected = _save_known_prior(tmp_path)
    npz_path = base_path.with_suffix(".npz")
    json_path = base_path.with_suffix(".json")

    assert npz_path.is_file()
    assert json_path.is_file()
    with np.load(npz_path, allow_pickle=False) as archive:
        saved_arrays = {name: archive[name] for name in archive.files}
    assert all(array.dtype != object for array in saved_arrays.values())

    loaded = _load_known_prior(base_path)
    assert loaded.metadata == expected.metadata
    assert _arrays(loaded).keys() == _arrays(expected).keys()
    for name, expected_array in _arrays(expected).items():
        np.testing.assert_array_equal(_arrays(loaded)[name], expected_array)


def test_joint_validity_uses_minimum_sample_count_without_fallback(tmp_path: Path) -> None:
    base_path, expected = _save_known_prior(tmp_path, minimum_sample_count=2)
    loaded = _load_known_prior(base_path)

    expected_validity = _arrays(expected)["joint_count"] >= 2
    np.testing.assert_array_equal(loaded.joint_valid, expected_validity)
    np.testing.assert_array_equal(
        _arrays(loaded)["joint_count"],
        _arrays(expected)["joint_count"],
    )
    np.testing.assert_array_equal(
        _arrays(loaded)["category_mean"],
        _arrays(expected)["category_mean"],
    )


def test_existing_prior_requires_explicit_overwrite(tmp_path: Path) -> None:
    statistics = _build_statistics()
    base_path = tmp_path / "scp_prior"
    save_scp_prior(statistics, base_path)
    original_npz = base_path.with_suffix(".npz").read_bytes()
    original_json = base_path.with_suffix(".json").read_bytes()

    with pytest.raises(FileExistsError):
        save_scp_prior(statistics, base_path)

    assert base_path.with_suffix(".npz").read_bytes() == original_npz
    assert base_path.with_suffix(".json").read_bytes() == original_json

    save_scp_prior(statistics, base_path, overwrite=True)
    _load_known_prior(base_path)


@pytest.mark.parametrize(
    ("override_name", "override_value"),
    [
        ("expected_num_classes", 3),
        ("expected_latent_shape", (2, 4, 4)),
        ("expected_vae_source", "different/vae"),
        ("expected_vae_subfolder", "vae"),
        ("expected_vae_scaling_factor", 0.18215),
        ("expected_controlnet_latent_channels", 4),
    ],
)
def test_load_rejects_incompatible_configuration(
    tmp_path: Path,
    override_name: str,
    override_value: object,
) -> None:
    base_path, _ = _save_known_prior(tmp_path)

    with pytest.raises(ValueError):
        _load_known_prior(base_path, **{override_name: override_value})


def test_load_rejects_corrupted_npz(tmp_path: Path) -> None:
    base_path, _ = _save_known_prior(tmp_path)
    base_path.with_suffix(".npz").write_bytes(b"not-a-valid-npz")

    with pytest.raises(ValueError):
        _load_known_prior(base_path)


def test_load_rejects_missing_json(tmp_path: Path) -> None:
    base_path, _ = _save_known_prior(tmp_path)
    base_path.with_suffix(".json").unlink()

    with pytest.raises((FileNotFoundError, ValueError)):
        _load_known_prior(base_path)


def test_load_rejects_missing_required_array(tmp_path: Path) -> None:
    base_path, _ = _save_known_prior(tmp_path)
    with np.load(base_path.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays.pop("joint_count")
    _rewrite_npz(base_path, arrays)

    with pytest.raises(ValueError):
        _load_known_prior(base_path)


def test_load_rejects_invalid_array_shape(tmp_path: Path) -> None:
    base_path, _ = _save_known_prior(tmp_path)
    with np.load(base_path.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    arrays["category_mean"] = arrays["category_mean"][:, :1]
    _rewrite_npz(base_path, arrays)

    with pytest.raises(ValueError):
        _load_known_prior(base_path)


@pytest.mark.parametrize(
    ("array_name", "invalid_dtype"),
    [
        ("spatial_mean", np.int32),
        ("joint_count", np.float32),
    ],
)
def test_load_rejects_invalid_array_dtype(
    tmp_path: Path,
    array_name: str,
    invalid_dtype: np.dtype,
) -> None:
    base_path, _ = _save_known_prior(tmp_path)
    with np.load(base_path.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    arrays[array_name] = arrays[array_name].astype(invalid_dtype)
    _rewrite_npz(base_path, arrays)

    with pytest.raises(ValueError):
        _load_known_prior(base_path)


@pytest.mark.parametrize(
    ("array_name", "invalid_value"),
    [
        ("spatial_variance", -1.0),
        ("category_mean", np.nan),
        ("joint_variance", np.inf),
    ],
)
def test_load_rejects_invalid_numeric_values(
    tmp_path: Path,
    array_name: str,
    invalid_value: float,
) -> None:
    base_path, _ = _save_known_prior(tmp_path)
    with np.load(base_path.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    arrays[array_name].flat[0] = invalid_value
    _rewrite_npz(base_path, arrays)

    with pytest.raises(ValueError):
        _load_known_prior(base_path)


def test_load_rejects_unsupported_format_version(tmp_path: Path) -> None:
    base_path, _ = _save_known_prior(tmp_path)
    json_path = base_path.with_suffix(".json")
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    metadata["format_version"] = 999
    json_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        _load_known_prior(base_path)
