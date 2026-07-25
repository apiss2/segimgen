import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

FORMAT_VERSION = 1
_ARRAY_NAMES = frozenset(
    {
        "spatial_mean",
        "spatial_variance",
        "category_mean",
        "category_variance",
        "category_count",
        "joint_mean",
        "joint_variance",
        "joint_count",
    }
)


def normalize_vae_source(source: str) -> str:
    path = Path(source)
    if path.exists():
        return str(path.resolve())
    return source


@dataclass(frozen=True)
class SCPPriorStatistics:
    spatial_mean: np.ndarray
    spatial_variance: np.ndarray
    category_mean: np.ndarray
    category_variance: np.ndarray
    category_count: np.ndarray
    joint_mean: np.ndarray
    joint_variance: np.ndarray
    joint_count: np.ndarray
    metadata: dict[str, Any]

    @property
    def category_valid(self) -> np.ndarray:
        return self.category_count > 0

    @property
    def joint_valid(self) -> np.ndarray:
        minimum = int(self.metadata["minimum_sample_count"])
        return (self.joint_count > 0) & (self.joint_count >= minimum)

    @property
    def arrays(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in sorted(_ARRAY_NAMES)}


class SCPPriorAccumulator:
    """潜在事前分布を全潜在の保持なしに逐次集計する。"""

    def __init__(
        self,
        *,
        num_classes: int,
        ignore_index: int | None,
        minimum_sample_count: int,
        minimum_variance: float,
    ) -> None:
        if num_classes <= 0:
            raise ValueError("num_classesは正の整数である必要があります")
        if minimum_sample_count <= 0:
            raise ValueError("minimum_sample_countは正の整数である必要があります")
        if minimum_variance < 0.0 or not math.isfinite(minimum_variance):
            raise ValueError("minimum_varianceは有限な非負値である必要があります")

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.minimum_sample_count = minimum_sample_count
        self.minimum_variance = minimum_variance
        self.image_count = 0
        self.latent_shape: tuple[int, int, int] | None = None
        self._spatial_mean: np.ndarray | None = None
        self._spatial_m2: np.ndarray | None = None
        self._category_mean: np.ndarray | None = None
        self._category_m2: np.ndarray | None = None
        self._category_count: np.ndarray | None = None
        self._joint_mean: np.ndarray | None = None
        self._joint_m2: np.ndarray | None = None
        self._joint_count: np.ndarray | None = None

    def _initialize(self, latent_shape: tuple[int, int, int]) -> None:
        channels, height, width = latent_shape
        if min(latent_shape) <= 0:
            raise ValueError(f"潜在変数形状が不正です: {latent_shape}")

        self.latent_shape = latent_shape
        self._spatial_mean = np.zeros(latent_shape, dtype=np.float64)
        self._spatial_m2 = np.zeros(latent_shape, dtype=np.float64)
        self._category_mean = np.zeros((self.num_classes, channels), dtype=np.float64)
        self._category_m2 = np.zeros((self.num_classes, channels), dtype=np.float64)
        self._category_count = np.zeros((self.num_classes,), dtype=np.int64)
        self._joint_mean = np.zeros((height, width, self.num_classes, channels), dtype=np.float64)
        self._joint_m2 = np.zeros_like(self._joint_mean)
        self._joint_count = np.zeros((height, width, self.num_classes), dtype=np.int64)

    @staticmethod
    def _merge_group(
        mean: np.ndarray,
        m2: np.ndarray,
        count: int,
        values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        group_count = int(values.shape[0])
        if group_count == 0:
            return mean, m2, count

        group_mean = values.mean(axis=0, dtype=np.float64)
        centered = values - group_mean
        group_m2 = np.sum(centered * centered, axis=0, dtype=np.float64)
        total = count + group_count
        delta = group_mean - mean
        merged_mean = mean + delta * (group_count / total)
        merged_m2 = m2 + group_m2 + delta * delta * (count * group_count / total)
        return merged_mean, merged_m2, total

    def update(self, latents: torch.Tensor, masks: torch.Tensor) -> None:
        if latents.ndim != 4:
            raise ValueError("latentsは[B, C, H, W]である必要があります")
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        if masks.ndim != 3:
            raise ValueError("masksは[B, H, W]である必要があります")
        if latents.shape[0] != masks.shape[0]:
            raise ValueError("latentsとmasksのバッチサイズが一致しません")
        if not torch.isfinite(latents).all():
            raise ValueError("latentsに非有限値が含まれています")

        latent_shape = tuple(int(value) for value in latents.shape[1:])
        if self.latent_shape is None:
            self._initialize(latent_shape)
        elif latent_shape != self.latent_shape:
            raise ValueError(
                f"潜在変数形状が途中で変化しました: {latent_shape} != {self.latent_shape}"
            )

        target_hw = latent_shape[1:]
        resized_masks = F.interpolate(
            masks.unsqueeze(1).to(dtype=torch.float64),
            size=target_hw,
            mode="nearest",
        )[:, 0].to(dtype=torch.int64)
        latent_cpu = latents.detach().to(device="cpu", dtype=torch.float64).numpy()
        mask_cpu = resized_masks.detach().cpu().numpy()

        for latent, mask in zip(latent_cpu, mask_cpu, strict=True):
            self._update_sample(latent, mask)

    def _update_sample(self, latent: np.ndarray, mask: np.ndarray) -> None:
        assert self._spatial_mean is not None
        assert self._spatial_m2 is not None
        assert self._category_mean is not None
        assert self._category_m2 is not None
        assert self._category_count is not None
        assert self._joint_mean is not None
        assert self._joint_m2 is not None
        assert self._joint_count is not None

        self.image_count += 1
        delta = latent - self._spatial_mean
        self._spatial_mean += delta / self.image_count
        self._spatial_m2 += delta * (latent - self._spatial_mean)

        valid = np.ones(mask.shape, dtype=np.bool_)
        if self.ignore_index is not None:
            valid &= mask != self.ignore_index
        invalid_class = valid & ((mask < 0) | (mask >= self.num_classes))
        if np.any(invalid_class):
            invalid_values = np.unique(mask[invalid_class]).tolist()
            raise ValueError(f"マスクにクラス範囲外の値があります: {invalid_values}")

        tokens = np.moveaxis(latent, 0, -1)
        for class_index in range(self.num_classes):
            selected = tokens[valid & (mask == class_index)]
            (
                self._category_mean[class_index],
                self._category_m2[class_index],
                count,
            ) = self._merge_group(
                self._category_mean[class_index],
                self._category_m2[class_index],
                int(self._category_count[class_index]),
                selected,
            )
            self._category_count[class_index] = count

        rows, columns = np.nonzero(valid)
        classes = mask[rows, columns]
        old_count = self._joint_count[rows, columns, classes]
        old_mean = self._joint_mean[rows, columns, classes]
        values = tokens[rows, columns]
        new_count = old_count + 1
        joint_delta = values - old_mean
        new_mean = old_mean + joint_delta / new_count[:, None]
        new_m2 = self._joint_m2[rows, columns, classes] + joint_delta * (values - new_mean)
        self._joint_count[rows, columns, classes] = new_count
        self._joint_mean[rows, columns, classes] = new_mean
        self._joint_m2[rows, columns, classes] = new_m2

    def finalize(self, metadata: dict[str, Any] | None = None) -> SCPPriorStatistics:
        if self.image_count == 0 or self.latent_shape is None:
            raise ValueError("統計対象の画像がありません")
        assert self._spatial_mean is not None
        assert self._spatial_m2 is not None
        assert self._category_mean is not None
        assert self._category_m2 is not None
        assert self._category_count is not None
        assert self._joint_mean is not None
        assert self._joint_m2 is not None
        assert self._joint_count is not None

        spatial_variance = np.maximum(self._spatial_m2 / self.image_count, 0.0)
        category_variance = np.zeros_like(self._category_m2)
        category_nonzero = self._category_count > 0
        category_variance[category_nonzero] = (
            self._category_m2[category_nonzero] / self._category_count[category_nonzero, None]
        )
        category_variance = np.maximum(category_variance, 0.0)

        joint_variance = np.zeros_like(self._joint_m2)
        joint_nonzero = self._joint_count > 0
        joint_variance[joint_nonzero] = (
            self._joint_m2[joint_nonzero] / self._joint_count[joint_nonzero, None]
        )
        joint_variance = np.maximum(joint_variance, 0.0)

        result_metadata = {
            "format_version": FORMAT_VERSION,
            "image_count": self.image_count,
            "latent_shape": list(self.latent_shape),
            "num_classes": self.num_classes,
            "ignore_index": self.ignore_index,
            "minimum_sample_count": self.minimum_sample_count,
            "minimum_variance": self.minimum_variance,
        }
        if metadata is not None:
            result_metadata.update(metadata)

        return SCPPriorStatistics(
            spatial_mean=self._spatial_mean.copy(),
            spatial_variance=spatial_variance,
            category_mean=self._category_mean.copy(),
            category_variance=category_variance,
            category_count=self._category_count.copy(),
            joint_mean=self._joint_mean.copy(),
            joint_variance=joint_variance,
            joint_count=self._joint_count.copy(),
            metadata=result_metadata,
        )


def _artifact_paths(base_path: str | Path) -> tuple[Path, Path]:
    path = Path(base_path)
    if path.suffix.lower() in {".npz", ".json"}:
        path = path.with_suffix("")
    return Path(f"{path}.npz"), Path(f"{path}.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with path.open("wb") as file:
        np.savez_compressed(file, **arrays)
        file.flush()
        os.fsync(file.fileno())


def _write_json(path: Path, metadata: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def save_scp_prior(
    statistics: SCPPriorStatistics,
    base_path: str | Path,
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    npz_path, json_path = _artifact_paths(base_path)
    if not overwrite and (npz_path.exists() or json_path.exists()):
        raise FileExistsError(f"事前分布ファイルが既に存在します: {npz_path} または {json_path}")

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    npz_temp: Path | None = None
    json_temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=npz_path.parent,
            prefix=f".{npz_path.stem}.",
            suffix=".npz.tmp",
            delete=False,
        ) as file:
            npz_temp = Path(file.name)
        _write_npz(npz_temp, statistics.arrays)
        checksum = _sha256(npz_temp)

        disk_metadata = dict(statistics.metadata)
        disk_metadata["npz_sha256"] = checksum
        _validate_metadata(disk_metadata)
        _validate_arrays(statistics.arrays, disk_metadata)
        with tempfile.NamedTemporaryFile(
            dir=json_path.parent,
            prefix=f".{json_path.stem}.",
            suffix=".json.tmp",
            delete=False,
        ) as file:
            json_temp = Path(file.name)
        _write_json(json_temp, disk_metadata)

        os.replace(npz_temp, npz_path)
        npz_temp = None
        os.replace(json_temp, json_path)
        json_temp = None
    finally:
        if npz_temp is not None:
            npz_temp.unlink(missing_ok=True)
        if json_temp is not None:
            json_temp.unlink(missing_ok=True)

    return npz_path, json_path


def _validate_metadata(metadata: dict[str, Any]) -> None:
    required = {
        "format_version",
        "dataset",
        "split",
        "image_count",
        "vae",
        "vae_scaling_factor",
        "latent_shape",
        "num_classes",
        "ignore_index",
        "minimum_sample_count",
        "minimum_variance",
        "npz_sha256",
    }
    missing = required - metadata.keys()
    if missing:
        raise ValueError(f"JSONメタデータの必須項目がありません: {sorted(missing)}")
    if metadata["format_version"] != FORMAT_VERSION:
        raise ValueError(
            f"未対応のSCP事前分布形式です: {metadata['format_version']} != {FORMAT_VERSION}"
        )
    if not isinstance(metadata["vae"], dict):
        raise ValueError("VAE識別情報が不正です")
    if set(metadata["vae"]) != {"source", "subfolder"}:
        raise ValueError("VAE識別情報の項目が不正です")
    if not isinstance(metadata["vae"]["source"], str) or not metadata["vae"]["source"]:
        raise ValueError("VAE sourceが不正です")
    if metadata["vae"]["subfolder"] is not None and not isinstance(
        metadata["vae"]["subfolder"], str
    ):
        raise ValueError("VAE subfolderが不正です")
    for name in ("dataset", "split"):
        if not isinstance(metadata[name], str) or not metadata[name]:
            raise ValueError(f"{name}が不正です")
    latent_shape = metadata["latent_shape"]
    if (
        not isinstance(latent_shape, list)
        or len(latent_shape) != 3
        or any(not isinstance(value, int) or value <= 0 for value in latent_shape)
    ):
        raise ValueError("latent_shapeが不正です")
    if not isinstance(metadata["num_classes"], int) or metadata["num_classes"] <= 0:
        raise ValueError("num_classesが不正です")
    if not isinstance(metadata["image_count"], int) or metadata["image_count"] <= 0:
        raise ValueError("image_countが不正です")
    if (
        not isinstance(metadata["minimum_sample_count"], int)
        or metadata["minimum_sample_count"] <= 0
    ):
        raise ValueError("minimum_sample_countが不正です")
    scaling_factor = metadata["vae_scaling_factor"]
    if (
        not isinstance(scaling_factor, int | float)
        or not math.isfinite(scaling_factor)
        or scaling_factor <= 0
    ):
        raise ValueError("vae_scaling_factorが不正です")
    minimum_variance = metadata["minimum_variance"]
    if (
        not isinstance(minimum_variance, int | float)
        or not math.isfinite(minimum_variance)
        or minimum_variance < 0
    ):
        raise ValueError("minimum_varianceが不正です")
    if metadata["ignore_index"] is not None and not isinstance(metadata["ignore_index"], int):
        raise ValueError("ignore_indexが不正です")
    checksum = metadata["npz_sha256"]
    if (
        not isinstance(checksum, str)
        or len(checksum) != 64
        or any(character not in "0123456789abcdef" for character in checksum)
    ):
        raise ValueError("npz_sha256が不正です")


def _validate_arrays(arrays: dict[str, np.ndarray], metadata: dict[str, Any]) -> None:
    if set(arrays) != _ARRAY_NAMES:
        missing = sorted(_ARRAY_NAMES - arrays.keys())
        extra = sorted(arrays.keys() - _ARRAY_NAMES)
        raise ValueError(f"NPZ配列名が不正です: missing={missing}, extra={extra}")

    channels, height, width = metadata["latent_shape"]
    num_classes = metadata["num_classes"]
    expected_shapes = {
        "spatial_mean": (channels, height, width),
        "spatial_variance": (channels, height, width),
        "category_mean": (num_classes, channels),
        "category_variance": (num_classes, channels),
        "category_count": (num_classes,),
        "joint_mean": (height, width, num_classes, channels),
        "joint_variance": (height, width, num_classes, channels),
        "joint_count": (height, width, num_classes),
    }
    for name, expected_shape in expected_shapes.items():
        array = arrays[name]
        if array.shape != expected_shape:
            raise ValueError(f"{name}の形状が不正です: {array.shape} != {expected_shape}")
        expected_dtype = np.dtype(np.int64) if name.endswith("_count") else np.dtype(np.float64)
        if array.dtype != expected_dtype:
            raise ValueError(f"{name}の型が不正です: {array.dtype} != {expected_dtype}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name}に非有限値が含まれています")

    for name in ("spatial_variance", "category_variance", "joint_variance"):
        if np.any(arrays[name] < 0.0):
            raise ValueError(f"{name}に負の分散が含まれています")
    for name in ("category_count", "joint_count"):
        if np.any(arrays[name] < 0):
            raise ValueError(f"{name}に負の標本数が含まれています")
    if np.any(np.sum(arrays["joint_count"], axis=2) > metadata["image_count"]):
        raise ValueError("結合事前分布の位置別標本数が画像数を超えています")
    joint_category_count = np.sum(arrays["joint_count"], axis=(0, 1))
    if not np.array_equal(arrays["category_count"], joint_category_count):
        raise ValueError("カテゴリ事前分布と結合事前分布の標本数が一致しません")

    category_zero = arrays["category_count"] == 0
    if np.any(arrays["category_mean"][category_zero] != 0.0) or np.any(
        arrays["category_variance"][category_zero] != 0.0
    ):
        raise ValueError("標本数ゼロのカテゴリ統計が有効値として保存されています")
    joint_zero = arrays["joint_count"] == 0
    if np.any(arrays["joint_mean"][joint_zero] != 0.0) or np.any(
        arrays["joint_variance"][joint_zero] != 0.0
    ):
        raise ValueError("標本数ゼロの結合統計が有効値として保存されています")


def load_scp_prior(
    base_path: str | Path,
    *,
    expected_dataset: str,
    expected_split: str,
    expected_num_classes: int,
    expected_ignore_index: int | None,
    expected_latent_shape: tuple[int, int, int],
    expected_vae_source: str,
    expected_vae_subfolder: str | None,
    expected_vae_scaling_factor: float,
    expected_controlnet_latent_channels: int,
) -> SCPPriorStatistics:
    npz_path, json_path = _artifact_paths(base_path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"NPZファイルがありません: {npz_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"JSONファイルがありません: {json_path}")

    try:
        metadata_on_disk = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"JSONメタデータを読み込めません: {json_path}") from exc
    if not isinstance(metadata_on_disk, dict):
        raise ValueError("JSONメタデータのルートはオブジェクトである必要があります")
    _validate_metadata(metadata_on_disk)

    actual_checksum = _sha256(npz_path)
    if actual_checksum != metadata_on_disk["npz_sha256"]:
        raise ValueError("NPZのチェックサムがJSONメタデータと一致しません")

    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"NPZを読み込めません: {npz_path}") from exc
    _validate_arrays(arrays, metadata_on_disk)

    metadata = dict(metadata_on_disk)
    del metadata["npz_sha256"]
    incompatibilities: list[str] = []
    if metadata["dataset"] != expected_dataset:
        incompatibilities.append(f"dataset={metadata['dataset']} != {expected_dataset}")
    if metadata["split"] != expected_split:
        incompatibilities.append(f"split={metadata['split']} != {expected_split}")
    if metadata["num_classes"] != expected_num_classes:
        incompatibilities.append(f"num_classes={metadata['num_classes']} != {expected_num_classes}")
    if metadata["ignore_index"] != expected_ignore_index:
        incompatibilities.append(
            f"ignore_index={metadata['ignore_index']} != {expected_ignore_index}"
        )
    if tuple(metadata["latent_shape"]) != expected_latent_shape:
        incompatibilities.append(
            f"latent_shape={tuple(metadata['latent_shape'])} != {expected_latent_shape}"
        )

    vae = metadata["vae"]
    normalized_expected = normalize_vae_source(expected_vae_source)
    if vae["source"] != normalized_expected:
        incompatibilities.append(f"vae.source={vae['source']} != {normalized_expected}")
    if vae["subfolder"] != expected_vae_subfolder:
        incompatibilities.append(f"vae.subfolder={vae['subfolder']} != {expected_vae_subfolder}")
    if not math.isclose(
        metadata["vae_scaling_factor"],
        expected_vae_scaling_factor,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        incompatibilities.append(
            f"vae_scaling_factor={metadata['vae_scaling_factor']} != {expected_vae_scaling_factor}"
        )
    if metadata["latent_shape"][0] != expected_controlnet_latent_channels:
        incompatibilities.append(
            "ControlNet latent_channels="
            f"{expected_controlnet_latent_channels} != {metadata['latent_shape'][0]}"
        )
    if incompatibilities:
        raise ValueError("SCP事前分布に互換性がありません: " + "; ".join(incompatibilities))

    return SCPPriorStatistics(metadata=metadata, **arrays)
