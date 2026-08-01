"""IUGC2024 の train データを standard_pairs 形式へ変換する。"""

from __future__ import annotations

import argparse
import csv
import io
import shutil
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Protocol
from zipfile import ZipFile

import numpy as np
from PIL import Image


class TrainSource(Protocol):
    """train データのファイルを読み込むための共通インターフェース。"""

    def iter_files(self, directory: str) -> list[str]:
        """指定した train 配下のファイルを相対パスで返す。"""

    def open(self, relative_path: str) -> BinaryIO:
        """train 配下のファイルをバイナリで開く。"""


class DirectoryTrainSource:
    """展開済み train ディレクトリを読むソース。"""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir

    def iter_files(self, directory: str) -> list[str]:
        root = self.root_dir / Path(*PurePosixPath(directory).parts)
        if not root.is_dir():
            raise FileNotFoundError(f"train ディレクトリが見つかりません: {root}")
        return sorted(
            path.relative_to(self.root_dir).as_posix() for path in root.rglob("*") if path.is_file()
        )

    def open(self, relative_path: str) -> BinaryIO:
        path = self.root_dir / Path(*PurePosixPath(relative_path).parts)
        return path.open("rb")


class ZipTrainSource:
    """train/ を含む zip ファイルを読むソース。"""

    def __init__(self, archive: ZipFile) -> None:
        self.archive = archive

    def iter_files(self, directory: str) -> list[str]:
        prefix = f"train/{directory.strip('/')}/"
        return sorted(
            name.removeprefix("train/")
            for name in self.archive.namelist()
            if name.startswith(prefix) and not name.endswith("/")
        )

    def open(self, relative_path: str) -> BinaryIO:
        return self.archive.open(f"train/{relative_path}", "r")


@contextmanager
def open_train_source(source_path: Path) -> Iterator[TrainSource]:
    """展開済みディレクトリ、train zip、外側の DatasetV3 zip を開く。"""
    if source_path.is_dir():
        if (source_path / "train").is_dir():
            yield DirectoryTrainSource(source_path / "train")
            return
        if (source_path / "videos").is_dir() and (source_path / "seg").is_dir():
            yield DirectoryTrainSource(source_path)
            return
        raise FileNotFoundError(
            f"train または videos/seg を含むディレクトリではありません: {source_path}"
        )

    if not source_path.is_file() or source_path.suffix.lower() != ".zip":
        raise FileNotFoundError(
            f"IUGC2024 のディレクトリまたは zip が見つかりません: {source_path}"
        )

    with ZipFile(source_path) as archive:
        names = archive.namelist()
        if any(name.startswith("train/") for name in names):
            yield ZipTrainSource(archive)
            return

        train_archives = [
            name
            for name in names
            if PurePosixPath(name).name.startswith("train-")
            and PurePosixPath(name).suffix.lower() == ".zip"
        ]
        if len(train_archives) != 1:
            raise RuntimeError(
                "外側 zip 内の train zip を一意に特定できません: " + ", ".join(train_archives)
            )

        with tempfile.TemporaryDirectory(prefix="iugc2024_train_") as temp_dir:
            nested_path = Path(temp_dir) / "train.zip"
            with archive.open(train_archives[0], "r") as nested_file, nested_path.open("wb") as out:
                shutil.copyfileobj(nested_file, out)
            with ZipFile(nested_path) as train_archive:
                yield ZipTrainSource(train_archive)


@dataclass(frozen=True)
class VideoSamples:
    """1 本の動画から作成する画像・マスクの組。"""

    group_name: str
    video_path: str
    masks: dict[int, tuple[str, str]]


def parse_label_map(value: str) -> dict[int, int]:
    """``元ラベル:出力ラベル`` のカンマ区切り指定を解釈する。"""
    result: dict[int, int] = {}
    for item in value.split(","):
        source_label, separator, output_label = item.partition(":")
        if not separator or not source_label.strip() or not output_label.strip():
            raise ValueError(f"ラベル変換の形式が不正です: {item!r}")
        source = int(source_label)
        target = int(output_label)
        if source < 0 or target < 0:
            raise ValueError("ラベル値は 0 以上で指定してください")
        if source in result:
            raise ValueError(f"元ラベルが重複しています: {source}")
        result[source] = target

    if not result:
        raise ValueError("ラベル変換を 1 件以上指定してください")
    targets = sorted(result.values())
    if targets != list(range(len(targets))):
        raise ValueError("出力ラベルは 0 から始まる連続値で指定してください")
    return result


def _read_seg_info(source: TrainSource) -> list[dict[str, str]]:
    with source.open("seg/seg_info.csv") as binary_file:
        text_file = io.TextIOWrapper(binary_file, encoding="utf-8-sig", newline="")
        return list(csv.DictReader(text_file))


def _build_video_map(source: TrainSource) -> dict[str, list[str]]:
    video_map: dict[str, list[str]] = defaultdict(list)
    for relative_path in source.iter_files("videos"):
        path = PurePosixPath(relative_path)
        if path.suffix.lower() != ".avi":
            continue
        stem = path.stem
        video_map[stem].append(relative_path)
        if "__" in stem:
            video_map[stem.split("__", 1)[0]].append(relative_path)
    return video_map


def _build_mask_map(source: TrainSource) -> dict[str, dict[str, str]]:
    masks_by_group: dict[str, dict[str, str]] = defaultdict(dict)
    for relative_path in source.iter_files("seg"):
        path = PurePosixPath(relative_path)
        parts = path.parts
        if len(parts) != 4 or parts[0] != "seg" or parts[2] != "mask":
            continue
        if path.suffix.lower() != ".png":
            continue
        masks_by_group[parts[1]][path.name] = relative_path
    return masks_by_group


def _resolve_video(video_map: dict[str, list[str]], group_name: str) -> str:
    candidates = video_map.get(group_name, [])
    exact_candidates = [
        candidate for candidate in candidates if PurePosixPath(candidate).stem == group_name
    ]
    if exact_candidates:
        candidates = exact_candidates
    if len(candidates) != 1:
        raise RuntimeError(
            f"動画を一意に特定できません: {group_name} "
            f"(候補数={len(candidates)}, 候補={candidates})"
        )
    return candidates[0]


def _resolve_mask(
    masks_by_group: dict[str, dict[str, str]], group_name: str, frame_index: int
) -> tuple[str, str]:
    masks = masks_by_group.get(group_name, {})
    prefix = f"{group_name}_{frame_index}_"
    candidates = sorted(name for name in masks if name.startswith(prefix))
    if len(candidates) != 1:
        raise RuntimeError(
            f"マスクを一意に特定できません: {group_name} frame={frame_index} "
            f"(候補数={len(candidates)}, 候補={candidates})"
        )
    name = candidates[0]
    return name, masks[name]


def _parse_frame_indices(value: str, group_name: str) -> list[int]:
    indices: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            index = int(token)
        except ValueError as error:
            raise ValueError(f"フレーム番号が不正です: {group_name}: {token!r}") from error
        if index < 0:
            raise ValueError(f"フレーム番号は 0 以上で指定してください: {group_name}: {index}")
        if index in indices:
            raise ValueError(f"フレーム番号が重複しています: {group_name}: {index}")
        indices.append(index)
    return sorted(indices)


def _build_video_samples(source: TrainSource) -> list[VideoSamples]:
    video_map = _build_video_map(source)
    masks_by_group = _build_mask_map(source)
    result: list[VideoSamples] = []

    for row in _read_seg_info(source):
        filename = row.get("filename", "").strip()
        if not filename:
            raise ValueError("seg_info.csv に filename がない行があります")
        group_name = PurePosixPath(filename).stem
        indices = _parse_frame_indices(row.get("labeled_index", ""), group_name)
        if not indices:
            continue

        video_path = _resolve_video(video_map, group_name)
        masks: dict[int, tuple[str, str]] = {}
        for frame_index in indices:
            masks[frame_index] = _resolve_mask(masks_by_group, group_name, frame_index)
        result.append(VideoSamples(group_name, video_path, masks))

    if not result:
        raise RuntimeError("seg_info.csv から変換対象のフレームを見つけられません")
    return result


def _resolve_ffmpeg(executable: str) -> str:
    resolved = shutil.which(executable)
    if resolved is None and Path(executable).is_file():
        resolved = str(Path(executable).resolve())
    if resolved is None:
        raise FileNotFoundError(
            f"ffmpeg が見つかりません: {executable}. --ffmpeg で実行ファイルを指定してください"
        )
    return resolved


def _extract_video_frames(
    source: TrainSource,
    video_path: str,
    frame_indices: list[int],
    ffmpeg: str,
    work_dir: Path,
) -> dict[int, Path]:
    video_file = work_dir / "input.avi"
    frame_dir = work_dir / "frames"
    frame_dir.mkdir()
    with source.open(video_path) as source_file, video_file.open("wb") as target_file:
        shutil.copyfileobj(source_file, target_file)

    select_expression = "select=" + "+".join(f"eq(n\\,{index})" for index in frame_indices)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(video_file),
        "-map",
        "0:v:0",
        "-vf",
        select_expression,
        "-fps_mode",
        "vfr",
        "-start_number",
        "0",
        "-frames:v",
        str(len(frame_indices)),
        "-y",
        str(frame_dir / "frame_%05d.png"),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"動画フレームの抽出に失敗しました: {video_path}\n{result.stderr.strip()}"
        )

    frame_files = sorted(frame_dir.glob("frame_*.png"))
    if len(frame_files) != len(frame_indices):
        raise RuntimeError(
            f"抽出フレーム数が一致しません: {video_path} "
            f"(期待={len(frame_indices)}, 実際={len(frame_files)})"
        )
    return dict(zip(frame_indices, frame_files, strict=True))


def _convert_mask(
    source: TrainSource,
    mask_path: str,
    output_path: Path,
    label_map: dict[int, int],
) -> tuple[int, int]:
    with source.open(mask_path) as binary_file:
        with Image.open(binary_file) as mask_image:
            mask = np.asarray(mask_image)

    if mask.ndim != 2:
        raise ValueError(f"マスクが単一チャンネルではありません: {mask_path}: shape={mask.shape}")

    values = {int(value) for value in np.unique(mask)}
    unknown_values = sorted(values - label_map.keys())
    if unknown_values:
        raise ValueError(f"未定義のマスクラベルがあります: {mask_path}: {unknown_values}")

    converted = np.zeros(mask.shape, dtype=np.uint8)
    for source_label, output_label in label_map.items():
        converted[mask == source_label] = output_label

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(converted).save(output_path)
    return mask.shape[1], mask.shape[0]


def _ensure_output_paths(paths: Iterator[Path], overwrite: bool) -> None:
    if overwrite:
        return
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "出力先に既存ファイルがあります。上書きする場合は --overwrite を指定してください: "
            + existing[0]
        )


def prepare_dataset(
    source_path: Path,
    output_dir: Path,
    label_map: dict[int, int],
    ffmpeg_executable: str,
    overwrite: bool,
    max_videos: int | None,
) -> None:
    """IUGC2024 train の画像・マスクを出力する。"""
    if max_videos is not None and max_videos <= 0:
        raise ValueError("--max-videos は 1 以上で指定してください")

    ffmpeg = _resolve_ffmpeg(ffmpeg_executable)
    image_root = output_dir / "images" / "train"
    mask_root = output_dir / "masks" / "train"

    with open_train_source(source_path) as source:
        video_samples = _build_video_samples(source)
        if max_videos is not None:
            video_samples = video_samples[:max_videos]
        sample_count = sum(len(video.masks) for video in video_samples)
        print(f"変換対象: {len(video_samples)} 動画、{sample_count} フレーム")

        with tempfile.TemporaryDirectory(prefix="iugc2024_frames_") as temp_dir:
            temp_root = Path(temp_dir)
            for video_number, video in enumerate(video_samples, start=1):
                output_paths = (
                    path
                    for _, (_, mask_path) in video.masks.items()
                    for path in (
                        image_root / video.group_name / Path(mask_path).name,
                        mask_root / video.group_name / Path(mask_path).name,
                    )
                )
                _ensure_output_paths(output_paths, overwrite)

                print(
                    f"[{video_number}/{len(video_samples)}] "
                    f"{video.group_name}: {len(video.masks)} フレーム"
                )
                with tempfile.TemporaryDirectory(dir=temp_root) as video_temp_dir:
                    frames = _extract_video_frames(
                        source=source,
                        video_path=video.video_path,
                        frame_indices=sorted(video.masks),
                        ffmpeg=ffmpeg,
                        work_dir=Path(video_temp_dir),
                    )
                    for frame_index, (mask_name, mask_path) in video.masks.items():
                        image_output = image_root / video.group_name / mask_name
                        mask_output = mask_root / video.group_name / mask_name
                        mask_size = _convert_mask(source, mask_path, mask_output, label_map)
                        with Image.open(frames[frame_index]) as image:
                            if image.size != mask_size:
                                raise ValueError(
                                    f"画像とマスクのサイズが一致しません: {video.group_name} "
                                    f"frame={frame_index} image={image.size} "
                                    f"mask={mask_size}"
                                )
                        image_output.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(frames[frame_index], image_output)

    print(f"完了: images/train と masks/train を {output_dir} に作成しました")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="IUGC2024 DatasetV3 の train を usimgen の standard_pairs 形式へ変換します。"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("datasets/IUGC2024/DatasetV3.zip"),
        help="DatasetV3.zip、train zip、または展開済み DatasetV3/train のパス",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/IUGC2024"),
        help="images/train と masks/train を作成するデータセットルート",
    )
    parser.add_argument(
        "--label-map",
        default="0:0,7:1,8:2",
        help="マスクの元ラベルから連続クラスへの変換。既定値は 0:0,7:1,8:2",
    )
    parser.add_argument(
        "--ffmpeg",
        default="ffmpeg",
        help="ffmpeg 実行ファイルの名前またはパス",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="先頭から処理する動画数。動作確認用に指定します",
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
        label_map = parse_label_map(args.label_map)
        prepare_dataset(
            source_path=args.source,
            output_dir=args.output_dir,
            label_map=label_map,
            ffmpeg_executable=args.ffmpeg,
            overwrite=args.overwrite,
            max_videos=args.max_videos,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
