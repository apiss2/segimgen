"""cardiacUDC の train を standard_pairs 形式へ変換する。"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

DATASET_DIR_NAME = "cardiacUDC_dataset"
DEFAULT_MIN_MASK_SUM = 100
DEFAULT_NUM_CLASSES = 5


@dataclass(frozen=True)
class VolumeSample:
    """1 本の train 動画と有効なラベルフレーム。"""

    group_name: str
    stem: str
    image_path: Path
    label_path: Path
    frame_indices: tuple[int, ...]


def _resolve_executable(executable: str, label: str) -> str:
    resolved = shutil.which(executable)
    if resolved is None and Path(executable).is_file():
        resolved = str(Path(executable).resolve())
    if resolved is None:
        raise FileNotFoundError(
            f"{label} が見つかりません: {executable}. オプションで実行ファイルを指定してください"
        )
    return resolved


def _run_7zip(seven_zip: str, archive_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        seven_zip,
        "x",
        "-y",
        str(archive_path),
        f"-o{output_dir}",
        "-bso0",
        "-bsp0",
        "-bse1",
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        details = result.stderr.strip()
        raise RuntimeError(f"7-Zip による展開に失敗しました: {archive_path}\n{details}")


def _find_split_final(parts_dir: Path) -> Path:
    part_files = [path for path in parts_dir.iterdir() if path.is_file()]
    volumes = []
    for path in part_files:
        match = re.fullmatch(r"(.+)\.z(\d{2})", path.name, re.IGNORECASE)
        if match:
            volumes.append((match.group(1), int(match.group(2)), path))

    if not volumes:
        zip_files = [path for path in part_files if path.suffix.lower() == ".zip"]
        if len(zip_files) != 1:
            raise RuntimeError(f"分割 ZIP の最終片を特定できません: {parts_dir}")
        return zip_files[0]

    bases = {base for base, _, _ in volumes}
    if len(bases) != 1:
        raise RuntimeError(f"分割 ZIP の名前が一致しません: {sorted(bases)}")
    base = next(iter(bases))
    indices = sorted(index for _, index, _ in volumes)
    expected_indices = list(range(1, max(indices) + 1))
    if indices != expected_indices:
        raise RuntimeError(
            f"分割 ZIP の片が不足しています: {base} (検出={indices}, 期待={expected_indices})"
        )

    candidates = [
        path
        for path in part_files
        if path.name.lower() in {f"{base}.zip".lower(), f"{base}.change2zip".lower()}
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"分割 ZIP の最終片を特定できません: {base}")
    final_part = candidates[0]
    if final_part.suffix.lower() == ".zip":
        return final_part

    final_zip = parts_dir / f"{base}.zip"
    shutil.copyfile(final_part, final_zip)
    return final_zip


@contextmanager
def open_dataset_root(source_path: Path, seven_zip_executable: str) -> Iterator[Path]:
    """外側 ZIP と分割 ZIP を展開し、実データのルートを返す。"""
    if source_path.is_dir():
        dataset_root = source_path / DATASET_DIR_NAME
        if not dataset_root.is_dir():
            dataset_root = source_path
        if not any(dataset_root.glob("Site_*")):
            raise FileNotFoundError(f"cardiacUDC のデータルートが見つかりません: {source_path}")
        yield dataset_root
        return

    if not source_path.is_file():
        raise FileNotFoundError(f"cardiacUDC のアーカイブが見つかりません: {source_path}")

    with tempfile.TemporaryDirectory(prefix="cardiacudc_") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        parts_dir = temp_dir / "parts"
        data_dir = temp_dir / "data"
        _run_7zip(seven_zip_executable, source_path, parts_dir)
        final_zip = _find_split_final(parts_dir)
        _run_7zip(seven_zip_executable, final_zip, data_dir)

        dataset_root = data_dir / DATASET_DIR_NAME
        if not dataset_root.is_dir():
            raise RuntimeError(f"展開後のデータルートが見つかりません: {dataset_root}")
        yield dataset_root


def _integer_array(array: np.ndarray, path: Path) -> np.ndarray:
    if not np.issubdtype(array.dtype, np.integer):
        if not np.all(np.isfinite(array)) or not np.all(array == np.floor(array)):
            raise ValueError(f"整数ラベルとして解釈できません: {path}")
        array = array.astype(np.int64)
    return array


def _load_label_frames(
    label_path: Path,
    expected_shape: tuple[int, ...],
    min_mask_sum: int,
    num_classes: int,
) -> tuple[np.ndarray, tuple[int, ...]]:
    label_image = nib.load(str(label_path))
    if tuple(label_image.shape) != expected_shape:
        raise ValueError(
            f"画像とラベルの shape が一致しません: {label_path} "
            f"(label={label_image.shape}, image={expected_shape})"
        )
    if len(label_image.shape) != 3:
        raise ValueError(f"3 次元の NIfTI ではありません: {label_path}: {label_image.shape}")

    labels = _integer_array(np.asanyarray(label_image.dataobj), label_path)
    values = np.unique(labels)
    if values.size > 0 and (values.min() < 0 or values.max() >= num_classes):
        raise ValueError(
            f"ラベル値が [0, {num_classes - 1}] の範囲外です: {label_path}: {values.tolist()}"
        )

    frame_scores = labels.sum(axis=(0, 1), dtype=np.int64)
    frame_indices = tuple(
        int(index) for index in np.flatnonzero(frame_scores > min_mask_sum).tolist()
    )
    return labels, frame_indices


def discover_samples(
    dataset_root: Path,
    min_mask_sum: int,
    num_classes: int,
    skip_invalid: bool,
) -> tuple[list[VolumeSample], int, list[str], list[str]]:
    """train のうち、対応する有効ラベルがあるフレームを収集する。"""
    samples: list[VolumeSample] = []
    no_label_count = 0
    no_frame_paths: list[str] = []
    invalid_paths: list[str] = []

    image_paths = sorted(
        path
        for path in dataset_root.rglob("*_image.nii.gz")
        if path.parent.name.startswith("Site_")
    )
    for image_path in image_paths:
        label_path = image_path.with_name(image_path.name.replace("_image.nii.gz", "_label.nii.gz"))
        relative = image_path.relative_to(dataset_root).as_posix()
        if not label_path.exists():
            no_label_count += 1
            continue

        try:
            image_shape = tuple(nib.load(str(image_path)).shape)
            labels, frame_indices = _load_label_frames(
                label_path=label_path,
                expected_shape=image_shape,
                min_mask_sum=min_mask_sum,
                num_classes=num_classes,
            )
            del labels
        except Exception as error:
            if not skip_invalid:
                raise RuntimeError(f"サンプルの検証に失敗しました: {relative}: {error}") from error
            invalid_paths.append(f"{relative}: {error}")
            continue

        if not frame_indices:
            no_frame_paths.append(relative)
            continue

        samples.append(
            VolumeSample(
                group_name=image_path.parent.name,
                stem=image_path.name.removesuffix("_image.nii.gz"),
                image_path=image_path,
                label_path=label_path,
                frame_indices=frame_indices,
            )
        )

    if not samples:
        raise RuntimeError("cardiacUDC train から変換対象を見つけられません")
    return samples, no_label_count, no_frame_paths, invalid_paths


def _to_image_frame(frame: np.ndarray, path: Path) -> np.ndarray:
    if frame.ndim != 2:
        raise ValueError(f"画像フレームが 2 次元ではありません: {path}: {frame.shape}")
    if not np.issubdtype(frame.dtype, np.integer):
        if not np.all(np.isfinite(frame)) or not np.all(frame == np.floor(frame)):
            raise ValueError(f"画像を uint8 に変換できません: {path}")
    if frame.min() < 0 or frame.max() > 255:
        raise ValueError(f"画像値が uint8 の範囲外です: {path}")
    return frame.astype(np.uint8, copy=False)


def _ensure_output_paths(samples: list[VolumeSample], output_dir: Path, overwrite: bool) -> None:
    if overwrite:
        return
    for sample in samples:
        for frame_index in sample.frame_indices:
            name = f"{sample.stem}_frame_{frame_index:04d}.png"
            for root_name in ("images", "masks"):
                path = output_dir / root_name / "train" / sample.group_name / name
                if path.exists():
                    raise FileExistsError(
                        "出力先に既存ファイルがあります。"
                        f"上書きする場合は --overwrite を指定してください: {path}"
                    )


def prepare_dataset(
    source_path: Path,
    output_dir: Path,
    seven_zip_executable: str,
    min_mask_sum: int,
    num_classes: int,
    overwrite: bool,
    skip_invalid: bool,
    max_volumes: int | None,
) -> None:
    """cardiacUDC train を画像・マスク PNG として出力する。"""
    if min_mask_sum < 0:
        raise ValueError("--min-mask-sum は 0 以上で指定してください")
    if num_classes <= 0:
        raise ValueError("--num-classes は 1 以上で指定してください")
    if max_volumes is not None and max_volumes <= 0:
        raise ValueError("--max-volumes は 1 以上で指定してください")

    seven_zip = _resolve_executable(seven_zip_executable, "7-Zip")
    with open_dataset_root(source_path, seven_zip) as dataset_root:
        samples, no_label_count, no_frame_paths, invalid_paths = discover_samples(
            dataset_root=dataset_root,
            min_mask_sum=min_mask_sum,
            num_classes=num_classes,
            skip_invalid=skip_invalid,
        )
        if max_volumes is not None:
            samples = samples[:max_volumes]
        _ensure_output_paths(samples, output_dir, overwrite)

        frame_count = sum(len(sample.frame_indices) for sample in samples)
        print(f"変換対象: {len(samples)} ボリューム、{frame_count} フレーム")
        print(f"ラベルなし画像: {no_label_count} 件")
        print(f"有効ラベルフレームなし: {len(no_frame_paths)} 件")
        if invalid_paths:
            print(f"無効サンプルをスキップ: {len(invalid_paths)} 件")
            for invalid_path in invalid_paths:
                print(f"  {invalid_path}")

        image_root = output_dir / "images" / "train"
        mask_root = output_dir / "masks" / "train"
        for volume_number, sample in enumerate(samples, start=1):
            print(
                f"[{volume_number}/{len(samples)}] {sample.group_name}/{sample.stem}: "
                f"{len(sample.frame_indices)} フレーム"
            )
            image_data = np.asanyarray(nib.load(str(sample.image_path)).dataobj)
            labels, frame_indices = _load_label_frames(
                label_path=sample.label_path,
                expected_shape=tuple(image_data.shape),
                min_mask_sum=min_mask_sum,
                num_classes=num_classes,
            )
            if frame_indices != sample.frame_indices:
                raise RuntimeError(f"事前検証後にラベルフレームが変化しました: {sample.label_path}")

            for frame_index in frame_indices:
                name = f"{sample.stem}_frame_{frame_index:04d}.png"
                image_frame = _to_image_frame(image_data[:, :, frame_index], sample.image_path)
                mask_frame = labels[:, :, frame_index].astype(np.uint8, copy=False)
                image_path = image_root / sample.group_name / name
                mask_path = mask_root / sample.group_name / name
                image_path.parent.mkdir(parents=True, exist_ok=True)
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image_frame).save(image_path)
                Image.fromarray(mask_frame).save(mask_path)

    print(f"完了: images/train と masks/train を {output_dir} に作成しました")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="cardiacUDC の train を usimgen の standard_pairs 形式へ変換します。"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("datasets/cardiacUDC/archive.zip"),
        help="外側 archive.zip、分割 ZIP のあるディレクトリ、または展開済みデータルート",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/cardiacUDC"),
        help="images/train と masks/train を作成するデータセットルート",
    )
    parser.add_argument(
        "--7zip",
        dest="seven_zip",
        default="7z",
        help="7-Zip 実行ファイルの名前またはパス",
    )
    parser.add_argument(
        "--min-mask-sum",
        type=int,
        default=DEFAULT_MIN_MASK_SUM,
        help="有効ラベルフレームと判定するマスク画素値合計の下限。既定値は 100",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=DEFAULT_NUM_CLASSES,
        help="マスクのクラス数。cardiacUDC view 4 の既定値は 5",
    )
    parser.add_argument(
        "--max-volumes",
        type=int,
        default=None,
        help="先頭から処理するボリューム数。動作確認用に指定します",
    )
    parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help="壊れた、または形式不正なラベルを警告してスキップする",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="既存の同名ファイルを上書きする",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        prepare_dataset(
            source_path=args.source,
            output_dir=args.output_dir,
            seven_zip_executable=args.seven_zip,
            min_mask_sum=args.min_mask_sum,
            num_classes=args.num_classes,
            overwrite=args.overwrite,
            skip_invalid=args.skip_invalid,
            max_volumes=args.max_volumes,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
