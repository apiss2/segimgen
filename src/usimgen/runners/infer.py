import json
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath

import torch
from torchvision.transforms import functional as TF

from usimgen.config.schema import ExperimentConfig
from usimgen.core.execution import ExecutionContext, resolve_execution_device
from usimgen.core.experiment import build_method_adapter
from usimgen.core.interfaces import Batch, slice_batch
from usimgen.data.builder import build_dataloader
from usimgen.infer.solvers import resolve_sampler
from usimgen.runners._cli import build_common_parser, load_config_from_args

_MANIFEST_FILENAME = "manifest.jsonl"
_MANIFEST_TEMP_FILENAME = ".manifest.jsonl.tmp"


def _contains_path(directory: Path, target: Path) -> bool:
    try:
        target.relative_to(directory)
    except ValueError:
        return False
    return True


def _prepare_output_directory(
    output_dir: Path,
    *,
    overwrite: bool,
    protected_paths: tuple[Path, ...],
) -> Path:
    resolved_output_dir = output_dir.resolve()
    if overwrite:
        resolved_protected_paths = (
            Path(resolved_output_dir.anchor),
            *(path.resolve() for path in protected_paths),
        )
        for protected_path in resolved_protected_paths:
            if _contains_path(resolved_output_dir, protected_path):
                raise ValueError(
                    "保護対象を包含する推論出力先は削除できません: "
                    f"output_dir={resolved_output_dir}, protected={protected_path}"
                )

    if resolved_output_dir.exists():
        if not resolved_output_dir.is_dir():
            raise NotADirectoryError(
                f"推論出力先がディレクトリではありません: {resolved_output_dir}"
            )
        if overwrite:
            shutil.rmtree(resolved_output_dir)
        elif any(resolved_output_dir.iterdir()):
            raise FileExistsError(
                "推論出力先が空ではありません。削除して再実行する場合は"
                f" infer.overwrite_output: true を指定してください: {resolved_output_dir}"
            )

    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    return resolved_output_dir


def _resolve_generated_relative_path(sample_id: str) -> PurePosixPath:
    if not sample_id or "\\" in sample_id:
        raise ValueError(f"不正なsample_idです: {sample_id!r}")

    sample_path = PurePosixPath(sample_id)
    windows_path = PureWindowsPath(sample_id)
    if (
        sample_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or ".." in sample_path.parts
        or sample_path.as_posix() != sample_id
    ):
        raise ValueError(f"sample_idは正規化済み相対POSIXパスである必要があります: {sample_id!r}")

    output_sample_path = sample_path
    if output_sample_path.suffix.lower() != ".png":
        output_sample_path = PurePosixPath(f"{output_sample_path.as_posix()}.png")
    return PurePosixPath("images") / output_sample_path


def _get_string_metadata(batch: Batch, key: str) -> list[str]:
    value = batch.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"推論バッチの'{key}'は文字列リストである必要があります")
    return value


def _save_generated_image(image: torch.Tensor, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = ((image.detach().to(device="cpu", dtype=torch.float32) + 1.0) / 2.0).clamp(
        0.0, 1.0
    )
    TF.to_pil_image(normalized).save(output_path)


def _build_manifest_record(
    *,
    sample_id: str,
    generated_path: PurePosixPath,
    reference_path: str,
    mask_path: str,
    seed: int | None,
    checkpoint_path: Path,
    method: str,
    sampler: str,
    num_inference_steps: int,
) -> dict[str, str | int | None]:
    return {
        "sample_id": sample_id,
        "generated_path": generated_path.as_posix(),
        "reference_path": str(Path(reference_path).resolve()),
        "mask_path": str(Path(mask_path).resolve()),
        "seed": seed,
        "checkpoint_path": str(checkpoint_path),
        "method": method,
        "sampler": sampler,
        "num_inference_steps": num_inference_steps,
    }


def run_infer(config: ExperimentConfig) -> int:
    if config.infer is None:
        raise ValueError("infer config is required for inference")

    checkpoint_path = config.infer.checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"推論チェックポイントが見つかりません: {checkpoint_path}")

    sampler = resolve_sampler(config.method.name, config.infer.sampler)
    execution_context = ExecutionContext.create(
        device=resolve_execution_device(),
        mixed_precision=config.train.mixed_precision,
        seed=config.infer.seed,
    )
    output_dir = _prepare_output_directory(
        config.infer.output_dir,
        overwrite=config.infer.overwrite_output,
        protected_paths=(
            checkpoint_path,
            config.data.root_dir,
            Path.cwd(),
            Path.home(),
        ),
    )

    execution_context.seed_all(config.infer.seed)
    dataloader = build_dataloader(
        config,
        split=config.infer.split,
        seed=config.infer.seed,
        batch_size_override=config.infer.batch_size,
        shuffle_override=False,
        drop_last_override=False,
    )
    adapter = build_method_adapter(config, execution_context)
    adapter.load_checkpoint(str(checkpoint_path), load_training_state=False)

    manifest_path = output_dir / _MANIFEST_FILENAME
    temporary_manifest_path = output_dir / _MANIFEST_TEMP_FILENAME
    total = 0
    seen_sample_ids: set[str] = set()
    seen_generated_paths: set[PurePosixPath] = set()

    try:
        with temporary_manifest_path.open("x", encoding="utf-8", newline="\n") as manifest_file:
            for batch in dataloader:
                remaining = config.infer.num_samples - total
                if remaining <= 0:
                    break

                sliced_batch = slice_batch(batch, remaining)
                sample_ids = _get_string_metadata(sliced_batch, "sample_id")
                image_paths = _get_string_metadata(sliced_batch, "image_path")
                mask_paths = _get_string_metadata(sliced_batch, "mask_path")
                generated_relative_paths: list[PurePosixPath] = []

                for sample_id in sample_ids:
                    if sample_id in seen_sample_ids:
                        raise ValueError(f"sample_idが重複しています: {sample_id}")
                    generated_relative_path = _resolve_generated_relative_path(sample_id)
                    if generated_relative_path in seen_generated_paths:
                        raise ValueError(
                            "sample_idから生成される出力パスが重複しています: "
                            f"{generated_relative_path}"
                        )
                    seen_sample_ids.add(sample_id)
                    seen_generated_paths.add(generated_relative_path)
                    generated_relative_paths.append(generated_relative_path)

                outputs = adapter.infer(sliced_batch, use_ema=config.infer.use_ema)
                generated_images = outputs.get("generated_image")
                if not isinstance(generated_images, torch.Tensor):
                    raise ValueError("infer output must contain tensor key 'generated_image'")
                if generated_images.ndim != 4:
                    raise ValueError("generated_imageはBCHWテンソルである必要があります")
                if generated_images.shape[0] != len(sample_ids):
                    raise ValueError(
                        "推論出力件数と入力標本件数が一致しません: "
                        f"generated={generated_images.shape[0]}, samples={len(sample_ids)}"
                    )

                for index, sample_id in enumerate(sample_ids):
                    generated_relative_path = generated_relative_paths[index]
                    generated_output_path = output_dir.joinpath(
                        *generated_relative_path.parts
                    ).resolve()
                    try:
                        generated_output_path.relative_to(output_dir)
                    except ValueError as error:
                        raise ValueError(
                            f"生成画像の出力先が出力ディレクトリ外です: {generated_output_path}"
                        ) from error

                    _save_generated_image(generated_images[index], generated_output_path)
                    record = _build_manifest_record(
                        sample_id=sample_id,
                        generated_path=generated_relative_path,
                        reference_path=image_paths[index],
                        mask_path=mask_paths[index],
                        seed=config.infer.seed,
                        checkpoint_path=checkpoint_path,
                        method=config.method.name,
                        sampler=sampler,
                        num_inference_steps=config.infer.num_inference_steps,
                    )
                    manifest_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total += 1

        if total != config.infer.num_samples:
            raise ValueError(
                "データセットの標本数がinfer.num_samplesより少ないため推論を完了できません: "
                f"requested={config.infer.num_samples}, generated={total}"
            )

        temporary_manifest_path.replace(manifest_path)
    except Exception:
        temporary_manifest_path.unlink(missing_ok=True)
        raise

    print(f"[infer] generated={total} output_dir={output_dir} batch_size={config.infer.batch_size}")
    return total


def main() -> None:
    parser = build_common_parser("Infer mask-to-image model")
    args = parser.parse_args()
    config = load_config_from_args(args)
    run_infer(config)


if __name__ == "__main__":
    main()
