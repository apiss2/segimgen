import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm

from usimgen.config.schema import ExperimentConfig
from usimgen.eval.fid import resolve_fid_device
from usimgen.eval.paired_metrics import SUPPORTED_EVAL_METRICS, PairedMetricAccumulator
from usimgen.utils.image_channels import resolve_pil_mode

MetricValue = float | int | str
MetricResults = dict[str, MetricValue]

_MANIFEST_FILENAME = "manifest.jsonl"
_REQUIRED_MANIFEST_KEYS = {
    "sample_id",
    "generated_path",
    "reference_path",
    "mask_path",
    "seed",
    "checkpoint_path",
    "method",
    "sampler",
    "num_inference_steps",
}


@dataclass(frozen=True)
class _ManifestRecord:
    sample_id: str
    generated_path: Path
    reference_path: Path
    mask_path: Path
    checkpoint_path: str
    method: str


def _require_string(payload: dict[str, object], key: str, *, line_number: int) -> str:
    value = payload[key]
    if not isinstance(value, str) or not value:
        raise ValueError(f"manifest {line_number}行目の'{key}'は空でない文字列が必要です")
    return value


def _resolve_manifest_generated_path(
    output_dir: Path,
    value: str,
    *,
    line_number: int,
) -> Path:
    if "\\" in value:
        raise ValueError(f"manifest {line_number}行目のgenerated_pathは相対POSIXパスが必要です")

    relative_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if (
        relative_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or ".." in relative_path.parts
        or relative_path.as_posix() != value
    ):
        raise ValueError(
            f"manifest {line_number}行目のgenerated_pathは正規化済み相対パスが必要です"
        )

    resolved_path = output_dir.joinpath(*relative_path.parts).resolve()
    try:
        resolved_path.relative_to(output_dir)
    except ValueError as error:
        raise ValueError(
            f"manifest {line_number}行目のgenerated_pathが出力先の外を参照しています"
        ) from error
    return resolved_path


def _resolve_manifest_absolute_path(
    value: str,
    *,
    key: str,
    line_number: int,
) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"manifest {line_number}行目の'{key}'は絶対パスが必要です")
    return path.resolve()


def _parse_manifest_record(
    payload: object,
    *,
    output_dir: Path,
    line_number: int,
) -> _ManifestRecord:
    if not isinstance(payload, dict):
        raise ValueError(f"manifest {line_number}行目はJSON objectである必要があります")

    missing_keys = _REQUIRED_MANIFEST_KEYS.difference(payload)
    if missing_keys:
        missing = ", ".join(sorted(missing_keys))
        raise ValueError(f"manifest {line_number}行目に必須項目がありません: {missing}")

    sample_id = _require_string(payload, "sample_id", line_number=line_number)
    generated_value = _require_string(payload, "generated_path", line_number=line_number)
    reference_value = _require_string(payload, "reference_path", line_number=line_number)
    mask_value = _require_string(payload, "mask_path", line_number=line_number)
    checkpoint_value = _require_string(payload, "checkpoint_path", line_number=line_number)
    method = _require_string(payload, "method", line_number=line_number)

    seed = payload["seed"]
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError(f"manifest {line_number}行目の'seed'は整数またはnullが必要です")
    sampler = payload["sampler"]
    if not isinstance(sampler, str) or not sampler:
        raise ValueError(f"manifest {line_number}行目の'sampler'は空でない文字列が必要です")
    num_inference_steps = payload["num_inference_steps"]
    if (
        not isinstance(num_inference_steps, int)
        or isinstance(num_inference_steps, bool)
        or num_inference_steps < 1
    ):
        raise ValueError(
            f"manifest {line_number}行目の'num_inference_steps'は1以上の整数が必要です"
        )

    return _ManifestRecord(
        sample_id=sample_id,
        generated_path=_resolve_manifest_generated_path(
            output_dir,
            generated_value,
            line_number=line_number,
        ),
        reference_path=_resolve_manifest_absolute_path(
            reference_value,
            key="reference_path",
            line_number=line_number,
        ),
        mask_path=_resolve_manifest_absolute_path(
            mask_value,
            key="mask_path",
            line_number=line_number,
        ),
        checkpoint_path=str(
            _resolve_manifest_absolute_path(
                checkpoint_value,
                key="checkpoint_path",
                line_number=line_number,
            )
        ),
        method=method,
    )


def _load_manifest(config: ExperimentConfig) -> list[_ManifestRecord]:
    assert config.infer is not None
    output_dir = config.infer.output_dir.resolve()
    manifest_path = output_dir / _MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"推論マニフェストが見つかりません: {manifest_path}")

    records: list[_ManifestRecord] = []
    seen_sample_ids: set[str] = set()
    seen_generated_paths: set[Path] = set()
    with manifest_path.open(encoding="utf-8") as manifest_file:
        for line_number, line in enumerate(manifest_file, start=1):
            if not line.strip():
                raise ValueError(f"manifest {line_number}行目が空です")
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"manifest {line_number}行目が不正なJSONです") from error
            record = _parse_manifest_record(
                payload,
                output_dir=output_dir,
                line_number=line_number,
            )
            if record.sample_id in seen_sample_ids:
                raise ValueError(f"manifest内でsample_idが重複しています: {record.sample_id}")
            if record.generated_path in seen_generated_paths:
                raise ValueError(
                    f"manifest内でgenerated_pathが重複しています: {record.generated_path}"
                )
            seen_sample_ids.add(record.sample_id)
            seen_generated_paths.add(record.generated_path)
            records.append(record)

    if len(records) != config.infer.num_samples:
        raise ValueError(
            "manifestの件数とinfer.num_samplesが一致しません: "
            f"manifest={len(records)}, expected={config.infer.num_samples}"
        )
    if not records:
        raise ValueError("manifestに評価対象がありません")

    checkpoint_paths = {record.checkpoint_path for record in records}
    methods = {record.method for record in records}
    if len(checkpoint_paths) != 1:
        raise ValueError("manifest内のcheckpoint_pathが一致しません")
    if len(methods) != 1:
        raise ValueError("manifest内のmethodが一致しません")

    for record in records:
        for label, path in (
            ("generated_path", record.generated_path),
            ("reference_path", record.reference_path),
            ("mask_path", record.mask_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"manifestの{label}が見つかりません: sample_id={record.sample_id}, path={path}"
                )
    return records


def _load_manifest_image_pair(
    record: _ManifestRecord,
    *,
    image_channels: int,
    image_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    with Image.open(record.generated_path) as generated_source:
        generated_channels = len(generated_source.getbands())
        generated_size = generated_source.size
        generated_image = generated_source.copy()
    with Image.open(record.reference_path) as reference_source:
        reference_channels = len(reference_source.getbands())
        reference_image = reference_source.copy()

    if generated_channels != reference_channels:
        raise ValueError(
            "生成画像と参照画像のチャンネル数が一致しません: "
            f"sample_id={record.sample_id}, generated={generated_channels}, "
            f"reference={reference_channels}"
        )
    if generated_channels != image_channels:
        raise ValueError(
            "画像チャンネル数がdata.image_channelsと一致しません: "
            f"sample_id={record.sample_id}, actual={generated_channels}, "
            f"expected={image_channels}"
        )

    expected_size = (image_size, image_size)
    if generated_size != expected_size:
        raise ValueError(
            "生成画像のサイズがdata.image_sizeと一致しません: "
            f"sample_id={record.sample_id}, actual={generated_size}, expected={expected_size}"
        )

    image_mode = resolve_pil_mode(image_channels)
    generated_image = generated_image.convert(image_mode)
    reference_image = reference_image.convert(image_mode)
    reference_image = TF.resize(
        reference_image,
        [image_size, image_size],
        InterpolationMode.BILINEAR,
    )
    return TF.to_tensor(generated_image), TF.to_tensor(reference_image)


def _load_manifest_batch(
    records: list[_ManifestRecord],
    *,
    image_channels: int,
    image_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generated_tensors: list[torch.Tensor] = []
    reference_tensors: list[torch.Tensor] = []
    for record in records:
        generated, reference = _load_manifest_image_pair(
            record,
            image_channels=image_channels,
            image_size=image_size,
        )
        generated_tensors.append(generated)
        reference_tensors.append(reference)
    return torch.stack(generated_tensors), torch.stack(reference_tensors)


def run_all_metrics(config: ExperimentConfig) -> MetricResults:
    if config.infer is None:
        raise ValueError("infer config is required for evaluation")

    records = _load_manifest(config)
    total_samples = len(records)
    eval_batch_size = max(int(config.eval.batch_size), 1)
    metric_device = resolve_fid_device()

    requested_metrics = set(config.eval.metrics)
    unsupported = requested_metrics.difference(SUPPORTED_EVAL_METRICS)
    if unsupported:
        unsupported_labels = ", ".join(sorted(unsupported))
        raise ValueError(f"Unsupported metric: {unsupported_labels}")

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
        generated_batch, reference_batch = _load_manifest_batch(
            records[start : start + eval_batch_size],
            image_channels=config.data.image_channels,
            image_size=config.data.image_size,
        )
        accumulator.update(real_batch=reference_batch, generated_batch=generated_batch)

    first_record = records[0]
    results: MetricResults = {
        "num_samples": total_samples,
        "manifest_num_samples": total_samples,
        "checkpoint_path": first_record.checkpoint_path,
        "method": first_record.method,
    }
    results.update(accumulator.finalize())
    return results


def save_metrics(results: MetricResults, output_dir: Path) -> tuple[Path, Path]:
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
