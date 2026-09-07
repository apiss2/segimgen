"""CardiacUDAのNIfTI変換、共通メタデータ、フレーム列データセット。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import nibabel as nib
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from usimgen.config.schema import CardiacUDAConfig, DataConfig
from usimgen.data.adapters import mask_to_onehot
from usimgen.utils.image_channels import resolve_pil_mode

DEFAULT_GROUP_SPLITS: dict[str, str] = {
    "Site_G_100": "train",
    "Site_G_20": "train",
    "Site_G_29": "train",
    "Site_R_126": "train",
    "Site_R_52": "train",
    "label_all_frame": "val",
    "Site_R_73": "exclude",
}


@dataclass(frozen=True, slots=True)
class CardiacUDAVolume:
    """1つのNIfTI動画と、そのラベルの存在状況。"""

    group_name: str
    patient_id: str
    video_id: str
    view_type: str
    image_path: Path
    mask_path: Path | None
    split: str
    frame_count: int
    mask_frame_indices: tuple[int, ...]
    source_member: str


@dataclass(frozen=True, slots=True)
class CardiacUDAFrame:
    """共通メタデータに保存する1フレーム。"""

    group_name: str
    patient_id: str
    video_id: str
    frame_index: int
    image_path: str
    mask_path: str | None
    split: str
    view_type: str
    has_mask: bool
    source_image_path: str
    source_mask_path: str | None
    source_member: str

    def as_dict(self) -> dict[str, object]:
        return {
            "group_name": self.group_name,
            "patient_id": self.patient_id,
            "video_id": self.video_id,
            "frame_index": self.frame_index,
            "image_path": self.image_path,
            "mask_path": self.mask_path,
            "split": self.split,
            "view_type": self.view_type,
            "has_mask": self.has_mask,
            "source_image_path": self.source_image_path,
            "source_mask_path": self.source_mask_path,
            "source_member": self.source_member,
        }


def _resolve_executable(executable: str) -> str:
    resolved = shutil.which(executable)
    if resolved is None and Path(executable).is_file():
        return str(Path(executable).resolve())
    if resolved is None:
        raise FileNotFoundError(f"7-Zipが見つかりません: {executable}")
    return resolved


def _run_7zip(executable: str, arguments: list[str]) -> None:
    result = subprocess.run(
        [_resolve_executable(executable), *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        details = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"7-Zipの処理に失敗しました: {details}")


def _find_dataset_root(directory: Path) -> Path:
    candidate = directory / "cardiacUDC_dataset"
    if candidate.is_dir():
        return candidate
    if any(
        child.is_dir() and (child.name.startswith("Site_") or child.name == "label_all_frame")
        for child in directory.iterdir()
    ):
        return directory
    raise FileNotFoundError(f"CardiacUDAのデータルートが見つかりません: {directory}")


@contextmanager
def open_cardiacudc_root(
    source_path: Path,
    *,
    seven_zip_executable: str,
) -> Iterator[tuple[Path, str]]:
    """展開済みディレクトリまたは分割アーカイブからデータルートを開く。"""

    source_path = source_path.expanduser().resolve()
    if source_path.is_dir():
        yield _find_dataset_root(source_path), str(source_path)
        return
    if not source_path.is_file():
        raise FileNotFoundError(f"CardiacUDAの入力が見つかりません: {source_path}")

    with tempfile.TemporaryDirectory(prefix="cardiacudc_") as temporary_name:
        temporary_root = Path(temporary_name)
        outer_root = temporary_root / "outer"
        nested_root = temporary_root / "nested"
        extracted_root = temporary_root / "extracted"
        outer_root.mkdir()
        nested_root.mkdir()
        extracted_root.mkdir()

        _run_7zip(
            seven_zip_executable,
            ["x", "-y", str(source_path), f"-o{outer_root}", "-bso0", "-bsp0", "-bse1"],
        )
        final_parts = sorted(outer_root.glob("*.change2zip"))
        if len(final_parts) != 1:
            raise RuntimeError(f"CardiacUDA分割アーカイブの終端が特定できません: {outer_root}")
        nested_zip = outer_root / "cardiacUDC_dataset.zip"
        shutil.copyfile(final_parts[0], nested_zip)
        _run_7zip(
            seven_zip_executable,
            ["x", "-y", str(nested_zip), f"-o{extracted_root}", "-bso0", "-bsp0", "-bse1"],
        )
        yield _find_dataset_root(extracted_root), str(source_path)


def _parse_video_name(name: str, group_name: str) -> tuple[str, str, str]:
    stem = name.removesuffix("_image.nii.gz")
    match = re.fullmatch(r"(?P<patient>.+)-(?P<view>\d+)", stem)
    if match is None:
        raise ValueError(f"患者IDとview番号をファイル名から解釈できません: {name}")
    patient_token = match.group("patient")
    # グループ名を含め、別サイトで同じ番号が現れた場合に同一患者と誤結合しない。
    patient_id = f"{group_name}:{patient_token}"
    video_id = f"{group_name}:{stem}"
    view_type = f"view_{match.group('view')}"
    return patient_id, video_id, view_type


def _integer_array(array: np.ndarray, path: Path) -> np.ndarray:
    if not np.issubdtype(array.dtype, np.integer):
        if not np.all(np.isfinite(array)) or not np.all(array == np.floor(array)):
            raise ValueError(f"整数ラベルとして解釈できません: {path}")
        array = array.astype(np.int64)
    return array


def _validate_image_shape(path: Path, shape: tuple[int, ...]) -> None:
    if len(shape) != 3:
        raise ValueError(f"画像は3次元のH×W×T NIfTIである必要があります: {path}: {shape}")


def _load_mask_frame_indices(
    mask_path: Path | None,
    *,
    expected_shape: tuple[int, ...],
    num_classes: int,
    min_mask_pixels: int,
) -> tuple[int, ...]:
    if mask_path is None:
        return ()
    mask_image = nib.load(str(mask_path))
    if tuple(mask_image.shape) != expected_shape:
        raise ValueError(
            "画像とマスクのshapeが一致しません: "
            f"image={expected_shape}, mask={mask_image.shape}, mask={mask_path}"
        )
    _validate_image_shape(mask_path, tuple(mask_image.shape))
    labels = _integer_array(np.asanyarray(mask_image.dataobj), mask_path)
    values = np.unique(labels)
    if values.size and (values.min() < 0 or values.max() >= num_classes):
        raise ValueError(
            f"マスクのクラス番号が範囲外です: {mask_path}, "
            f"expected=[0, {num_classes - 1}], actual={values.tolist()}"
        )
    frame_scores = np.count_nonzero(labels, axis=(0, 1))
    return tuple(int(index) for index in np.flatnonzero(frame_scores >= min_mask_pixels))


def _resolve_group_splits(
    root: Path,
    configured: Mapping[str, str],
) -> dict[str, str]:
    group_names = sorted(
        child.name
        for child in root.iterdir()
        if child.is_dir() and (child.name.startswith("Site_") or child.name == "label_all_frame")
    )
    split_by_group = dict(DEFAULT_GROUP_SPLITS)
    split_by_group.update(configured)
    missing = [name for name in group_names if name not in split_by_group]
    if missing:
        raise ValueError("CardiacUDAのグループに対するsplit設定がありません: " + ", ".join(missing))
    return {name: split_by_group[name] for name in group_names}


def discover_cardiacudc_volumes(
    dataset_root: Path,
    *,
    num_classes: int,
    min_mask_pixels: int,
    group_splits: Mapping[str, str] | None = None,
    max_volumes: int | None = None,
    skip_invalid: bool = False,
    invalid_paths: list[str] | None = None,
) -> list[CardiacUDAVolume]:
    """元データの実ファイルを読み、軸順序・shape・ラベル存在を検証する。"""

    dataset_root = _find_dataset_root(dataset_root.resolve())
    split_by_group = _resolve_group_splits(dataset_root, group_splits or {})
    volumes: list[CardiacUDAVolume] = []
    for group_name in sorted(split_by_group):
        group_root = dataset_root / group_name
        for image_path in sorted(group_root.glob("*_image.nii.gz")):
            if max_volumes is not None and len(volumes) >= max_volumes:
                return volumes
            patient_id, video_id, view_type = _parse_video_name(image_path.name, group_name)
            mask_path = image_path.with_name(
                image_path.name.replace("_image.nii.gz", "_label.nii.gz")
            )
            if not mask_path.is_file():
                mask_path = None
            try:
                image_header = nib.load(str(image_path))
                image_shape = tuple(image_header.shape)
                _validate_image_shape(image_path, image_shape)
                mask_indices = _load_mask_frame_indices(
                    mask_path,
                    expected_shape=image_shape,
                    num_classes=num_classes,
                    min_mask_pixels=min_mask_pixels,
                )
            except Exception as error:  # noqa: BLE001
                if not skip_invalid:
                    raise
                if invalid_paths is not None:
                    invalid_paths.append(
                        f"{image_path.relative_to(dataset_root).as_posix()}: "
                        f"{type(error).__name__}: {error}"
                    )
                continue
            volumes.append(
                CardiacUDAVolume(
                    group_name=group_name,
                    patient_id=patient_id,
                    video_id=video_id,
                    view_type=view_type,
                    image_path=image_path,
                    mask_path=mask_path,
                    split=split_by_group[group_name],
                    frame_count=image_shape[2],
                    mask_frame_indices=mask_indices,
                    source_member=image_path.relative_to(dataset_root).as_posix(),
                )
            )

    if not volumes:
        raise RuntimeError(f"CardiacUDAの動画が見つかりません: {dataset_root}")
    patient_splits: dict[str, str] = {}
    for volume in volumes:
        if volume.split == "exclude":
            continue
        previous = patient_splits.setdefault(volume.patient_id, volume.split)
        if previous != volume.split:
            raise ValueError(
                f"同一患者が複数splitに含まれています: {volume.patient_id}: "
                f"{previous} と {volume.split}"
            )
    return volumes


def _as_uint8_image(frame: np.ndarray, path: Path) -> np.ndarray:
    if frame.ndim != 2:
        raise ValueError(f"画像フレームが2次元ではありません: {path}: {frame.shape}")
    if not np.issubdtype(frame.dtype, np.integer):
        if not np.all(np.isfinite(frame)) or not np.all(frame == np.floor(frame)):
            raise ValueError(f"フレームごとの輝度正規化をせずuint8化できません: {path}")
    if frame.min() < 0 or frame.max() > 255:
        raise ValueError(f"画像値がuint8の範囲外です: {path}: {frame.min()}..{frame.max()}")
    return frame.astype(np.uint8, copy=False)


def _resize_pair(
    image_frame: np.ndarray,
    mask_frame: np.ndarray | None,
    *,
    image_size: int,
) -> tuple[Image.Image, Image.Image | None]:
    image = Image.fromarray(image_frame, mode="L")
    image = TF.resize(image, [image_size, image_size], InterpolationMode.BILINEAR)
    if mask_frame is None:
        return image, None
    mask = Image.fromarray(mask_frame.astype(np.uint8, copy=False), mode="L")
    mask = TF.resize(mask, [image_size, image_size], InterpolationMode.NEAREST)
    return image, mask


def _source_location(source_path: Path, volume: CardiacUDAVolume) -> str:
    if source_path.is_dir():
        return str(volume.image_path.resolve())
    return f"{source_path.resolve()}::{volume.source_member}"


def _frame_metadata(
    volume: CardiacUDAVolume,
    *,
    frame_index: int,
    prepared_image_path: str,
    prepared_mask_path: str | None,
    source_path: Path,
) -> CardiacUDAFrame:
    has_mask = frame_index in volume.mask_frame_indices
    source_mask = None
    if volume.mask_path is not None:
        if source_path.is_dir():
            source_mask = str(volume.mask_path.resolve())
        else:
            source_member = volume.mask_path.relative_to(volume.image_path.parents[1]).as_posix()
            source_mask = f"{source_path.resolve()}::{source_member}"
    return CardiacUDAFrame(
        group_name=volume.group_name,
        patient_id=volume.patient_id,
        video_id=volume.video_id,
        frame_index=frame_index,
        image_path=prepared_image_path,
        mask_path=prepared_mask_path,
        split=volume.split,
        view_type=volume.view_type,
        has_mask=has_mask,
        source_image_path=_source_location(source_path, volume),
        source_mask_path=source_mask,
        source_member=volume.source_member,
    )


def prepare_cardiacudc(
    config: CardiacUDAConfig,
    *,
    image_size: int,
    num_classes: int,
    overwrite: bool = False,
) -> Path:
    """CardiacUDAを標準の画像・マスクPNGと共通JSONLへ変換する。"""

    output_root = config.prepared_root.expanduser().resolve()
    source_path = config.source_root.expanduser().resolve()
    if output_root == source_path or output_root in source_path.parents:
        raise ValueError("prepared_rootをsource_root内部に置くことはできません")
    if output_root.exists():
        if not overwrite and any(output_root.iterdir()):
            raise FileExistsError(f"変換先が空ではありません: {output_root}")
        if overwrite:
            shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    with open_cardiacudc_root(
        source_path,
        seven_zip_executable=config.seven_zip_executable,
    ) as (dataset_root, _):
        invalid_paths: list[str] = []
        volumes = discover_cardiacudc_volumes(
            dataset_root,
            num_classes=num_classes,
            min_mask_pixels=config.min_mask_pixels,
            group_splits=config.group_splits,
            max_volumes=config.max_volumes,
            skip_invalid=config.skip_invalid,
            invalid_paths=invalid_paths,
        )
        metadata_path = output_root / config.metadata_filename
        records: list[CardiacUDAFrame] = []
        for volume in volumes:
            if volume.split == "exclude":
                continue
            try:
                image_data = np.asanyarray(nib.load(str(volume.image_path)).dataobj)
                label_data = (
                    np.asanyarray(nib.load(str(volume.mask_path)).dataobj)
                    if volume.mask_path is not None
                    else None
                )
            except Exception as error:  # noqa: BLE001
                if not config.skip_invalid:
                    raise
                invalid_paths.append(f"{volume.source_member}: {type(error).__name__}: {error}")
                continue
            for frame_index in range(volume.frame_count):
                has_mask = frame_index in volume.mask_frame_indices
                relative_image = PurePosixPath(
                    "images",
                    volume.split,
                    volume.group_name,
                    f"{volume.video_id.split(':', 1)[1]}_frame_{frame_index:04d}.png",
                )
                image_output = output_root.joinpath(*relative_image.parts)
                image_output.parent.mkdir(parents=True, exist_ok=True)
                mask_relative = None
                mask_output = None
                if has_mask:
                    mask_relative = PurePosixPath(
                        "masks",
                        volume.split,
                        volume.group_name,
                        f"{volume.video_id.split(':', 1)[1]}_frame_{frame_index:04d}.png",
                    )
                    mask_output = output_root.joinpath(*mask_relative.parts)
                    mask_output.parent.mkdir(parents=True, exist_ok=True)
                mask_frame = (
                    label_data[:, :, frame_index] if has_mask and label_data is not None else None
                )
                image, mask = _resize_pair(
                    _as_uint8_image(image_data[:, :, frame_index], volume.image_path),
                    mask_frame,
                    image_size=image_size,
                )
                image.save(image_output)
                if mask is not None and mask_output is not None:
                    mask.save(mask_output)
                records.append(
                    _frame_metadata(
                        volume,
                        frame_index=frame_index,
                        prepared_image_path=relative_image.as_posix(),
                        prepared_mask_path=mask_relative.as_posix() if mask_relative else None,
                        source_path=source_path,
                    )
                )

        with metadata_path.open("w", encoding="utf-8", newline="\n") as file:
            for record in records:
                file.write(json.dumps(record.as_dict(), ensure_ascii=False) + "\n")

        split_summary: dict[str, dict[str, int]] = defaultdict(
            lambda: {"frames": 0, "masked_frames": 0}
        )
        for record in records:
            split_summary[record.split]["frames"] += 1
            split_summary[record.split]["masked_frames"] += int(record.has_mask)
        info = {
            "schema_version": 1,
            "source_root": str(source_path),
            "official_split_available": False,
            "split_policy": "configured group mapping; default is annotation-coverage based",
            "image_axis_order": "first two NIfTI axes are image axes and third axis is frame_index",
            "image_resize": "bilinear",
            "mask_resize": "nearest",
            "per_frame_intensity_normalization": False,
            "mask_class_values": list(range(num_classes)),
            "image_size": image_size,
            "num_classes": num_classes,
            "min_mask_pixels": config.min_mask_pixels,
            "volumes": len(volumes),
            "records": len(records),
            "groups": sorted({volume.group_name for volume in volumes}),
            "split_summary": dict(split_summary),
            "invalid_volumes": invalid_paths,
        }
        (output_root / "dataset_info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return metadata_path


def _read_metadata(metadata_path: Path) -> list[dict[str, object]]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"CardiacUDAメタデータが見つかりません: {metadata_path}")
    records: list[dict[str, object]] = []
    with metadata_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"メタデータ{line_number}行目が空です")
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"メタデータ{line_number}行目がobjectではありません")
            records.append(payload)
    return records


def _resolve_prepared_path(root: Path, value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("準備済みファイルパスがありません")
    path = Path(value)
    return path if path.is_absolute() else root.joinpath(*PurePosixPath(value).parts)


class CardiacUDAFrameDataset(Dataset):
    """準備済みCardiacUDAを既存の静止画学習契約で返す。"""

    def __init__(self, config: DataConfig, split: str, metadata_path: Path) -> None:
        self.root_dir = metadata_path.resolve().parent
        self.image_size = config.image_size
        self.image_mode = resolve_pil_mode(config.image_channels)
        self.num_classes = config.num_classes
        self.ignore_index = config.ignore_index
        records = _read_metadata(metadata_path)
        self.records = [
            record
            for record in records
            if record.get("split") == split and bool(record.get("has_mask"))
        ]
        if not self.records:
            raise RuntimeError(f"CardiacUDAのsplitに有効なマスク付きフレームがありません: {split}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        record = self.records[index]
        image_path = _resolve_prepared_path(self.root_dir, record.get("image_path"))
        mask_path = _resolve_prepared_path(self.root_dir, record.get("mask_path"))
        with Image.open(image_path) as source:
            image = source.convert(self.image_mode)
        with Image.open(mask_path) as source:
            mask = source.copy()
        image = TF.resize(image, [self.image_size, self.image_size], InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.image_size, self.image_size], InterpolationMode.NEAREST)
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64))
        return {
            "image": TF.to_tensor(image) * 2.0 - 1.0,
            "mask_index": mask_tensor,
            "semantic_map": mask_to_onehot(
                mask_tensor,
                num_classes=self.num_classes,
                ignore_index=self.ignore_index,
            ),
            "sample_id": (
                f"{record['patient_id']}/{record['video_id']}/"
                f"frame_{int(record['frame_index']):04d}"
            ),
            "patient_id": str(record["patient_id"]),
            "video_id": str(record["video_id"]),
            "frame_index": str(record["frame_index"]),
            "image_path": str(image_path.resolve()),
            "mask_path": str(mask_path.resolve()),
        }


class CardiacUDASequenceDataset(Dataset):
    """同一動画内のマスク付き連続区間だけを返す。"""

    def __init__(
        self,
        *,
        root_dir: Path,
        metadata_path: Path,
        data_config: DataConfig,
        split: str,
        sequence_length: int,
        frame_stride: int,
    ) -> None:
        if sequence_length <= 0 or frame_stride <= 0:
            raise ValueError("sequence_lengthとframe_strideは正数である必要があります")
        self.root_dir = root_dir.resolve()
        self.image_size = data_config.image_size
        self.image_mode = resolve_pil_mode(data_config.image_channels)
        self.num_classes = data_config.num_classes
        self.ignore_index = data_config.ignore_index
        records = [
            record
            for record in _read_metadata(metadata_path)
            if record.get("split") == split and bool(record.get("has_mask"))
        ]
        grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
        for record in records:
            grouped[(str(record["patient_id"]), str(record["video_id"]))].append(record)

        self.sequences: list[list[dict[str, object]]] = []
        for group_records in grouped.values():
            ordered = sorted(group_records, key=lambda item: int(item["frame_index"]))
            by_index = {int(record["frame_index"]): record for record in ordered}
            for start in ordered:
                start_index = int(start["frame_index"])
                indices = [start_index + offset * frame_stride for offset in range(sequence_length)]
                if any(index not in by_index for index in indices):
                    continue
                self.sequences.append([by_index[index] for index in indices])

        if not self.sequences:
            raise RuntimeError(
                f"連続するマスク付き区間がありません: split={split}, "
                f"sequence_length={sequence_length}, frame_stride={frame_stride}"
            )

    def __len__(self) -> int:
        return len(self.sequences)

    def _load_record(
        self, record: dict[str, object]
    ) -> tuple[torch.Tensor, torch.Tensor, Path, Path]:
        image_path = _resolve_prepared_path(self.root_dir, record.get("image_path"))
        mask_path = _resolve_prepared_path(self.root_dir, record.get("mask_path"))
        with Image.open(image_path) as source:
            image = source.convert(self.image_mode)
        with Image.open(mask_path) as source:
            mask = source.copy()
        image = TF.resize(image, [self.image_size, self.image_size], InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.image_size, self.image_size], InterpolationMode.NEAREST)
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64))
        return (
            TF.to_tensor(image) * 2.0 - 1.0,
            mask_tensor,
            image_path.resolve(),
            mask_path.resolve(),
        )

    def __getitem__(self, index: int) -> dict[str, object]:
        records = self.sequences[index]
        loaded = [self._load_record(record) for record in records]
        images = torch.stack([item[0] for item in loaded])
        masks = torch.stack([item[1] for item in loaded])
        semantic_maps = torch.stack(
            [mask_to_onehot(mask, self.num_classes, self.ignore_index) for mask in masks]
        )
        return {
            "images": images,
            "masks": masks,
            "semantic_maps": semantic_maps,
            "patient_id": str(records[0]["patient_id"]),
            "video_id": str(records[0]["video_id"]),
            "frame_indices": [int(record["frame_index"]) for record in records],
            "image_paths": [str(item[2]) for item in loaded],
            "mask_paths": [str(item[3]) for item in loaded],
        }


def build_cardiacudc_sequence_dataset(
    config: CardiacUDAConfig,
    data_config: DataConfig,
    *,
    split: str | None = None,
    sequence_length: int | None = None,
    frame_stride: int | None = None,
) -> CardiacUDASequenceDataset:
    root_dir = config.prepared_root.expanduser().resolve()
    metadata_path = root_dir / config.metadata_filename
    return CardiacUDASequenceDataset(
        root_dir=root_dir,
        metadata_path=metadata_path,
        data_config=data_config,
        split=split or config.sequence_split,
        sequence_length=sequence_length or config.sequence_length,
        frame_stride=frame_stride or config.frame_stride,
    )
