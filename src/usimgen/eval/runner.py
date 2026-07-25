import csv
import json
import math
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm

from usimgen.config.schema import ExperimentConfig
from usimgen.data.builder import build_dataloader
from usimgen.eval.fid import resolve_fid_device
from usimgen.eval.paired_metrics import SUPPORTED_EVAL_METRICS, PairedMetricAccumulator
from usimgen.utils.image_channels import resolve_pil_mode


def _load_generated_image_paths(output_dir: Path) -> list[Path]:
    image_paths = sorted(output_dir.glob("*.png"))
    if len(image_paths) == 0:
        raise ValueError(f"No generated images found in: {output_dir}")
    return image_paths


def _load_generated_batch(image_paths: list[Path], *, image_channels: int) -> torch.Tensor:
    tensors: list[torch.Tensor] = []
    image_mode = resolve_pil_mode(image_channels)
    for path in image_paths:
        image = Image.open(path).convert(image_mode)
        tensors.append(TF.to_tensor(image))
    return torch.stack(tensors, dim=0)


class _ReferenceImageBuffer:
    def __init__(self, config: ExperimentConfig, batch_size: int) -> None:
        split = "val"
        if config.infer is not None:
            split = config.infer.split

        self._iterator = iter(build_dataloader(config, split=split, batch_size_override=batch_size))
        self._buffer: torch.Tensor | None = None

    def take(self, num_samples: int) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        remaining = num_samples

        while remaining > 0:
            if self._buffer is None or self._buffer.shape[0] == 0:
                try:
                    batch = next(self._iterator)
                except StopIteration as error:
                    raise ValueError(
                        "Reference dataset has fewer samples than generated images"
                    ) from error

                self._buffer = ((batch["image"] + 1.0) / 2.0).clamp(0.0, 1.0).detach().cpu()

            assert self._buffer is not None
            take_count = min(remaining, self._buffer.shape[0])
            chunks.append(self._buffer[:take_count])
            self._buffer = self._buffer[take_count:]
            remaining -= take_count

        return torch.cat(chunks, dim=0)


def _prepare_metric_batch(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    return images.to(device=device, dtype=torch.float32)


def run_all_metrics(config: ExperimentConfig) -> dict[str, float]:
    if config.infer is None:
        raise ValueError("infer config is required for evaluation")

    generated_paths = _load_generated_image_paths(config.infer.output_dir)
    total_samples = len(generated_paths)
    eval_batch_size = max(int(config.eval.batch_size), 1)
    metric_device = resolve_fid_device()

    requested_metrics = set(config.eval.metrics)
    unsupported = requested_metrics.difference(SUPPORTED_EVAL_METRICS)
    if unsupported:
        unsupported_labels = ", ".join(sorted(unsupported))
        raise ValueError(f"Unsupported metric: {unsupported_labels}")

    reference_buffer = _ReferenceImageBuffer(config, batch_size=eval_batch_size)
    num_batches = math.ceil(total_samples / eval_batch_size)
    accumulator = PairedMetricAccumulator(
        requested_metrics=requested_metrics,
        device=metric_device,
        clip_model_name_or_path=config.eval.clip_model_name_or_path,
    )

    progress = tqdm(
        range(0, total_samples, eval_batch_size),
        total=num_batches,
        desc=f"eval:{metric_device.type}",
        dynamic_ncols=True,
        disable=not config.eval.show_progress,
    )

    for start in progress:
        generated_batch = _load_generated_batch(
            generated_paths[start : start + eval_batch_size],
            image_channels=config.data.image_channels,
        )
        real_batch = reference_buffer.take(generated_batch.shape[0])
        real_batch_device = _prepare_metric_batch(real_batch, metric_device)
        generated_batch_device = _prepare_metric_batch(generated_batch, metric_device)
        accumulator.update(real_batch=real_batch_device, generated_batch=generated_batch_device)

    results: dict[str, float] = {"num_samples": float(total_samples)}
    results.update(accumulator.finalize())
    return results


def save_metrics(results: dict[str, float], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_csv_path = output_dir / "metrics.csv"
    with metrics_csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        for key, value in results.items():
            writer.writerow([key, value])

    return metrics_path, metrics_csv_path
