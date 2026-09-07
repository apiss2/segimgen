"""CardiacUDAの準備、可視化、ControlNet連続生成、評価CLI。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

from usimgen.config.loader import load_experiment_config
from usimgen.config.schema import CardiacUDAConfig, ExperimentConfig
from usimgen.core.execution import ExecutionContext, resolve_execution_device
from usimgen.core.experiment import build_method_adapter
from usimgen.data.cardiacudc import (
    CardiacUDASequenceDataset,
    build_cardiacudc_sequence_dataset,
    prepare_cardiacudc,
)
from usimgen.eval.lpips import compute_lpips
from usimgen.eval.temporal import build_basic_temporal_metrics, mean_psnr, mean_ssim
from usimgen.infer.sequence_noise import build_sequence_noise


def _require_cardiac_config(config: ExperimentConfig) -> CardiacUDAConfig:
    if config.cardiacudc is None:
        raise ValueError("config.cardiacudcが必要です")
    return config.cardiacudc


def _safe_name(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_" for character in value
    )


def _load_rgb(path: Path) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("RGB")
    return TF.to_tensor(image)


def _save_tensor_image(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor = image.detach().float().cpu()
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.min() < 0.0:
        tensor = (tensor + 1.0) / 2.0
    TF.to_pil_image(tensor.clamp(0.0, 1.0)).save(path)


def _mask_image(mask: torch.Tensor, num_classes: int) -> Image.Image:
    class_index = mask.detach().cpu().long().clamp(0, num_classes - 1)
    colors = torch.stack(
        [
            (class_index * 37) % 256,
            (class_index * 67) % 256,
            (class_index * 97) % 256,
        ],
        dim=-1,
    ).to(torch.uint8)
    return Image.fromarray(colors.numpy(), mode="RGB")


def _overlay_mask(image: Image.Image, mask: Image.Image) -> Image.Image:
    image_rgba = image.convert("RGBA")
    mask_rgba = mask.convert("RGBA")
    alpha = mask_rgba.getchannel("R").point(lambda value: 0 if value == 0 else 130)
    mask_rgba.putalpha(alpha)
    return Image.alpha_composite(image_rgba, mask_rgba).convert("RGB")


def _write_inspection_sheet(
    config: ExperimentConfig,
    *,
    output_path: Path,
    split: str,
    max_videos: int,
) -> Path:
    cardiac_config = _require_cardiac_config(config)
    root = cardiac_config.prepared_root.expanduser().resolve()
    metadata_path = root / cardiac_config.metadata_filename
    payloads: list[dict[str, object]] = []
    with metadata_path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                payload = json.loads(line)
                if payload["split"] == split and payload["has_mask"]:
                    payloads.append(payload)
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for payload in payloads:
        grouped[(str(payload["patient_id"]), str(payload["video_id"]))].append(payload)
    selected_groups = sorted(grouped.items())[:max_videos]
    if not selected_groups:
        raise RuntimeError(f"可視化できるマスク付き動画がありません: split={split}")

    tile_width, tile_height = 300, 230
    rows: list[list[Image.Image]] = []
    for _, records in selected_groups:
        records = sorted(records, key=lambda item: int(item["frame_index"]))
        positions = torch.linspace(0, len(records) - 1, steps=min(6, len(records))).long().tolist()
        row: list[Image.Image] = []
        for position in positions:
            record = records[position]
            image = _load_rgb(root / PurePosixPath(str(record["image_path"])))
            mask_path = root / PurePosixPath(str(record["mask_path"]))
            with Image.open(mask_path) as mask_source:
                mask_array = np.asarray(mask_source).copy()
            mask = _mask_image(torch.from_numpy(mask_array), config.data.num_classes)
            panel = _overlay_mask(TF.to_pil_image(image), mask).resize(
                (tile_width, tile_height - 30), Image.Resampling.BILINEAR
            )
            tile = Image.new("RGB", (tile_width, tile_height), "white")
            tile.paste(panel, (0, 30))
            ImageDraw.Draw(tile).text(
                (4, 6),
                f"{record['video_id']} frame={record['frame_index']}",
                fill="black",
            )
            row.append(tile)
        rows.append(row)

    columns = max(len(row) for row in rows)
    sheet = Image.new("RGB", (columns * tile_width, len(rows) * tile_height), "white")
    for row_index, row in enumerate(rows):
        for column_index, tile in enumerate(row):
            sheet.paste(tile, (column_index * tile_width, row_index * tile_height))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def run_prepare(config: ExperimentConfig, *, overwrite: bool) -> Path:
    cardiac_config = _require_cardiac_config(config)
    metadata_path = prepare_cardiacudc(
        cardiac_config,
        image_size=config.data.image_size,
        num_classes=config.data.num_classes,
        overwrite=overwrite,
    )
    print(f"[cardiacudc] metadata={metadata_path}")
    return metadata_path


def run_inspect(
    config: ExperimentConfig,
    *,
    output_path: Path | None,
    split: str,
    max_videos: int,
) -> Path:
    cardiac_config = _require_cardiac_config(config)
    target = output_path or cardiac_config.prepared_root / f"inspection_{split}.png"
    result = _write_inspection_sheet(
        config,
        output_path=target,
        split=split,
        max_videos=max_videos,
    )
    print(f"[cardiacudc] inspection={result}")
    return result


def _write_comparison_video(panel_dir: Path, output_path: Path, fps: float) -> str:
    executable = shutil.which("ffmpeg")
    if executable is None:
        message = "ffmpegが見つからないためMP4を作成できません"
        (output_path.parent / "video_error.txt").write_text(message, encoding="utf-8")
        return message
    command = [
        executable,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(panel_dir / "frame_%04d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        message = result.stderr.strip() or "ffmpegがMP4作成に失敗しました"
        (output_path.parent / "video_error.txt").write_text(message, encoding="utf-8")
        return message
    return "ok"


def _comparison_panel(
    mask: torch.Tensor,
    reference: torch.Tensor,
    independent: torch.Tensor,
    common: torch.Tensor,
    *,
    num_classes: int,
) -> Image.Image:
    panels = [
        _mask_image(mask, num_classes),
        TF.to_pil_image(reference.clamp(0.0, 1.0)),
        TF.to_pil_image(independent.clamp(0.0, 1.0)),
        TF.to_pil_image(common.clamp(0.0, 1.0)),
    ]
    width, height = panels[0].size
    combined = Image.new("RGB", (width * len(panels), height))
    for index, panel in enumerate(panels):
        combined.paste(panel.convert("RGB"), (index * width, 0))
    return combined


def _build_adapter_for_inference(config: ExperimentConfig):
    if config.infer is None:
        raise ValueError("連続フレーム生成にはinfer設定が必要です")
    if config.method.name != "controlnet":
        raise ValueError("連続フレーム生成の対象はControlNetです")
    checkpoint = config.infer.checkpoint_path.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"ControlNetチェックポイントが見つかりません: {checkpoint}")
    context = ExecutionContext.create(
        device=resolve_execution_device(),
        mixed_precision=config.train.mixed_precision,
        seed=config.infer.seed,
    )
    context.seed_all(config.infer.seed)
    adapter = build_method_adapter(config, context)
    adapter.load_checkpoint(str(checkpoint), load_training_state=False)
    return adapter


def _generate_one_sequence(
    config: ExperimentConfig,
    adapter,
    dataset: CardiacUDASequenceDataset,
    sequence_index: int,
    output_root: Path,
) -> dict[str, object]:
    cardiac_config = _require_cardiac_config(config)
    item = dataset[sequence_index]
    images = item["images"]
    masks = item["masks"]
    semantic_maps = item["semantic_maps"]
    if not isinstance(images, torch.Tensor) or not isinstance(masks, torch.Tensor):
        raise TypeError("連続フレームデータセットの画像とマスクはTensorである必要があります")
    sequence_name = (
        f"{_safe_name(str(item['patient_id']))}__{_safe_name(str(item['video_id']))}"
        f"__start_{int(item['frame_indices'][0]):04d}"
    )
    sequence_root = output_root / sequence_name
    sequence_root.mkdir(parents=True, exist_ok=True)
    input_dir = sequence_root / "inputs"
    independent_dir = sequence_root / "independent_noise"
    common_dir = sequence_root / "common_noise"
    panel_dir = sequence_root / "comparison_frames"
    for directory in (input_dir, independent_dir, common_dir, panel_dir):
        directory.mkdir(parents=True, exist_ok=True)

    latent_shape = (
        1,
        int(adapter.latent_channels),
        int(images.shape[-2]) // int(adapter.vae_scale_factor),
        int(images.shape[-1]) // int(adapter.vae_scale_factor),
    )
    independent_noises, common_noises, independent_seeds, common_seed = build_sequence_noise(
        latent_shape,
        base_seed=cardiac_config.seed,
        patient_id=str(item["patient_id"]),
        video_id=str(item["video_id"]),
        frame_indices=item["frame_indices"],
    )
    independent_images: list[torch.Tensor] = []
    common_images: list[torch.Tensor] = []
    frame_records: list[dict[str, object]] = []
    for frame_position, frame_index in enumerate(item["frame_indices"]):
        reference = ((images[frame_position] + 1.0) / 2.0).clamp(0.0, 1.0)
        independent = adapter.infer(
            {"semantic_map": semantic_maps[frame_position].unsqueeze(0)},
            use_ema=config.infer.use_ema if config.infer else None,
            initial_noise=independent_noises[frame_position],
        )["generated_image"][0]
        common = adapter.infer(
            {"semantic_map": semantic_maps[frame_position].unsqueeze(0)},
            use_ema=config.infer.use_ema if config.infer else None,
            initial_noise=common_noises[frame_position],
        )["generated_image"][0]
        independent = ((independent + 1.0) / 2.0).clamp(0.0, 1.0)
        common = ((common + 1.0) / 2.0).clamp(0.0, 1.0)
        independent_images.append(independent)
        common_images.append(common)
        frame_name = f"frame_{int(frame_index):04d}.png"
        mask_path = input_dir / f"mask_{frame_name}"
        reference_path = input_dir / f"reference_{frame_name}"
        independent_path = independent_dir / frame_name
        common_path = common_dir / frame_name
        panel_path = panel_dir / frame_name
        _mask_image(masks[frame_position], config.data.num_classes).save(mask_path)
        _save_tensor_image(reference, reference_path)
        _save_tensor_image(independent, independent_path)
        _save_tensor_image(common, common_path)
        _comparison_panel(
            masks[frame_position],
            reference,
            independent,
            common,
            num_classes=config.data.num_classes,
        ).save(panel_path)
        frame_records.append(
            {
                "patient_id": item["patient_id"],
                "video_id": item["video_id"],
                "frame_index": int(frame_index),
                "independent_seed": independent_seeds[frame_position],
                "common_seed": common_seed,
                "mask_path": str(mask_path.resolve()),
                "reference_path": str(reference_path.resolve()),
                "independent_path": str(independent_path.resolve()),
                "common_path": str(common_path.resolve()),
            }
        )

    frames_path = sequence_root / "frames.jsonl"
    with frames_path.open("w", encoding="utf-8", newline="\n") as file:
        for record in frame_records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    settings = {
        "method": config.method.name,
        "checkpoint_path": str(config.infer.checkpoint_path.expanduser().resolve()),
        "sequence_length": len(frame_records),
        "frame_stride": cardiac_config.frame_stride,
        "seed": cardiac_config.seed,
        "num_inference_steps": config.infer.num_inference_steps,
        "sampler": config.infer.sampler,
        "conditioning_scale": getattr(config.method, "conditioning_scale", None),
    }
    (sequence_root / "settings.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    video_path = sequence_root / "comparison.mp4"
    video_status = _write_comparison_video(panel_dir, video_path, cardiac_config.fps)
    summary = {
        "sequence_id": sequence_name,
        "patient_id": item["patient_id"],
        "video_id": item["video_id"],
        "frame_indices": item["frame_indices"],
        "sequence_dir": str(sequence_root.resolve()),
        "frames_path": str(frames_path.resolve()),
        "video_path": str(video_path.resolve()) if video_status == "ok" else None,
        "video_status": video_status,
    }
    return summary


def run_generate(config: ExperimentConfig, *, max_sequences: int | None, overwrite: bool) -> Path:
    cardiac_config = _require_cardiac_config(config)
    output_root = cardiac_config.sequence_output_dir.expanduser().resolve()
    if output_root.exists() and any(output_root.iterdir()):
        if not overwrite:
            raise FileExistsError(f"連続生成の出力先が空ではありません: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    dataset = build_cardiacudc_sequence_dataset(config=cardiac_config, data_config=config.data)
    adapter = _build_adapter_for_inference(config)
    summaries = []
    count = len(dataset) if max_sequences is None else min(len(dataset), max_sequences)
    for sequence_index in range(count):
        summary = _generate_one_sequence(config, adapter, dataset, sequence_index, output_root)
        summaries.append(summary)
        print(f"[cardiacudc] generated {sequence_index + 1}/{count}: {summary['sequence_id']}")
    index_path = output_root / "index.jsonl"
    with index_path.open("w", encoding="utf-8", newline="\n") as file:
        for summary in summaries:
            file.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return output_root


def _load_frame_records(sequence_dir: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with (sequence_dir / "frames.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))
    return records


def _safe_metric_mean(values: list[float]) -> float:
    valid = [value for value in values if not math.isnan(value)]
    return float(sum(valid) / len(valid)) if valid else math.nan


def _evaluate_sequence(sequence_dir: Path) -> tuple[dict[str, object], str | None]:
    records = _load_frame_records(sequence_dir)
    reference = torch.stack([_load_rgb(Path(str(record["reference_path"]))) for record in records])
    independent = torch.stack(
        [_load_rgb(Path(str(record["independent_path"]))) for record in records]
    )
    common = torch.stack([_load_rgb(Path(str(record["common_path"]))) for record in records])
    basic_independent = build_basic_temporal_metrics(reference, independent)
    basic_common = build_basic_temporal_metrics(reference, common)
    flattened_reference = reference
    flattened_independent = independent
    flattened_common = common
    metrics: dict[str, object] = {
        "sequence_id": sequence_dir.name,
        "frame_count": len(records),
        "independent_psnr": mean_psnr(flattened_reference, flattened_independent),
        "common_psnr": mean_psnr(flattened_reference, flattened_common),
        "independent_ssim": mean_ssim(flattened_reference, flattened_independent),
        "common_ssim": mean_ssim(flattened_reference, flattened_common),
        **{f"independent_{key}": value for key, value in basic_independent.items()},
        **{f"common_{key}": value for key, value in basic_common.items()},
    }
    lpips_error = None
    try:
        metrics["independent_lpips"] = compute_lpips(reference, independent)
        metrics["common_lpips"] = compute_lpips(reference, common)
        metrics["independent_adjacent_lpips"] = compute_lpips(independent[:-1], independent[1:])
        metrics["common_adjacent_lpips"] = compute_lpips(common[:-1], common[1:])
        metrics["reference_adjacent_lpips"] = compute_lpips(reference[:-1], reference[1:])
    except Exception as error:  # noqa: BLE001
        lpips_error = str(error)
        for key in (
            "independent_lpips",
            "common_lpips",
            "independent_adjacent_lpips",
            "common_adjacent_lpips",
            "reference_adjacent_lpips",
        ):
            metrics[key] = math.nan
    return metrics, lpips_error


def run_evaluate(config: ExperimentConfig) -> Path:
    cardiac_config = _require_cardiac_config(config)
    output_root = cardiac_config.sequence_output_dir.expanduser().resolve()
    index_path = output_root / "index.jsonl"
    if not index_path.is_file():
        raise FileNotFoundError(f"連続生成のindex.jsonlが見つかりません: {index_path}")
    rows: list[dict[str, object]] = []
    errors: dict[str, str] = {}
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        summary = json.loads(line)
        metrics, lpips_error = _evaluate_sequence(Path(str(summary["sequence_dir"])))
        rows.append(metrics)
        sequence_dir = Path(str(summary["sequence_dir"]))
        with (sequence_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["metric", "value"])
            for key, value in metrics.items():
                writer.writerow([key, value])
        if lpips_error is not None:
            errors[sequence_dir.name] = lpips_error

    keys = sorted({key for row in rows for key in row})
    summary_path = output_root / "temporal_metrics_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["scope", *keys])
        writer.writeheader()
        for row in rows:
            writer.writerow({"scope": "sequence", **row})
        aggregate = {
            key: _safe_metric_mean(
                [float(row[key]) for row in rows if isinstance(row.get(key), int | float)]
            )
            for key in keys
            if key not in {"sequence_id", "frame_count"}
        }
        writer.writerow({"scope": "aggregate", **aggregate})
    if errors:
        (output_root / "evaluation_errors.json").write_text(
            json.dumps(errors, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(f"[cardiacudc] temporal metrics={summary_path}")
    return summary_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CardiacUDAの事前検証")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("prepare", "NIfTIを共通PNG/JSONLへ変換"),
        ("inspect", "画像とマスクの対応を可視化"),
        ("generate", "ControlNetで独立/共通ノイズの連続生成"),
        ("evaluate", "静止画と時間方向のCSV評価"),
    ):
        subparser = subparsers.add_parser(command, help=help_text)
        subparser.add_argument("--config", nargs="+", required=True, type=Path)
        subparser.add_argument("--set", nargs="*", default=[])
        if command == "prepare":
            subparser.add_argument("--overwrite", action="store_true")
        elif command == "inspect":
            subparser.add_argument("--output", type=Path)
            subparser.add_argument("--split", default="val")
            subparser.add_argument("--max-videos", type=int, default=3)
        elif command == "generate":
            subparser.add_argument("--max-sequences", type=int)
            subparser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    config = load_experiment_config(config_paths=args.config, overrides=args.set)
    if args.command == "prepare":
        run_prepare(config, overwrite=args.overwrite)
    elif args.command == "inspect":
        run_inspect(config, output_path=args.output, split=args.split, max_videos=args.max_videos)
    elif args.command == "generate":
        run_generate(config, max_sequences=args.max_sequences, overwrite=args.overwrite)
    elif args.command == "evaluate":
        run_evaluate(config)


if __name__ == "__main__":
    main()
