import json
import time
from pathlib import Path

import torch

from usimgen.config.schema import ExperimentConfig
from usimgen.core.execution import ExecutionContext, resolve_execution_device
from usimgen.core.experiment import build_method_adapter
from usimgen.core.interfaces import TrainingProgress
from usimgen.data.builder import (
    ResumableBatchSampler,
    build_dataloader,
)
from usimgen.runners._cli import build_common_parser, load_config_from_args
from usimgen.utils.preview_generator import TrainPreviewGenerator
from usimgen.utils.tensorboard_logger import TrainTensorBoardLogger
from usimgen.utils.validation_monitor import TrainValidationMonitor

_BEST_CHECKPOINT_MODE_BY_METRIC = {
    "loss": "min",
    "fid": "min",
    "lpips": "min",
    "clip_similarity": "max",
}


def _resume_training_if_needed(
    config: ExperimentConfig,
    adapter,
    sampler: ResumableBatchSampler | None,
) -> TrainingProgress:
    if config.train.resume_checkpoint_path is None:
        return adapter.get_training_progress()

    data_sampler_state = adapter.load_checkpoint(str(config.train.resume_checkpoint_path))
    if sampler is not None:
        if data_sampler_state is None:
            raise ValueError("学習再開チェックポイントにdata_sampler_stateがありません")
        sampler.load_state_dict(data_sampler_state)
    progress = adapter.get_training_progress()
    print(
        "[train] resumed from checkpoint:"
        f" {config.train.resume_checkpoint_path}"
        f" (micro_step={progress.micro_step},"
        f" optimizer_step={progress.optimizer_step},"
        f" samples_seen={progress.samples_seen})"
    )
    return progress


def _resolve_best_checkpoint_mode(*, metric_name: str, checkpoint_mode: str) -> str:
    if checkpoint_mode != "auto":
        return checkpoint_mode

    resolved_mode = _BEST_CHECKPOINT_MODE_BY_METRIC.get(metric_name)
    if resolved_mode is None:
        raise ValueError(f"Unsupported best checkpoint metric: {metric_name}")
    return resolved_mode


def _validate_checkpoint_policy_config(config: ExperimentConfig) -> None:
    if config.train.checkpoint_policy != "latest+best":
        return

    if config.train.validation_every <= 0:
        raise ValueError(
            "train.validation_every must be > 0 when train.checkpoint_policy is 'latest+best'"
        )

    best_metric = config.train.best_checkpoint_metric
    if best_metric != "loss" and best_metric not in config.train.validation_metrics:
        raise ValueError(
            "train.best_checkpoint_metric must be 'loss' or be included in "
            "train.validation_metrics when train.checkpoint_policy is 'latest+best'"
        )

    _resolve_best_checkpoint_mode(
        metric_name=best_metric,
        checkpoint_mode=config.train.best_checkpoint_mode,
    )


def _validate_trainable_method(config: ExperimentConfig) -> None:
    if config.method.name == "scp_diff":
        raise NotImplementedError(
            "SCP-Diffは学習非対応の推論専用手法です。"
            "学習済みControlNetチェックポイントをinfer.checkpoint_pathに指定してください"
        )


def _load_best_checkpoint_score(
    *,
    output_dir: Path,
    metric_name: str,
    checkpoint_mode: str,
) -> float | None:
    metadata_path = output_dir / "best.json"
    if not metadata_path.exists():
        return None

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    if payload.get("metric") != metric_name or payload.get("mode") != checkpoint_mode:
        return None

    score = payload.get("score")
    if not isinstance(score, int | float):
        raise ValueError("Invalid score in best checkpoint metadata")
    return float(score)


def _save_best_checkpoint_metadata(
    *,
    output_dir: Path,
    step: int,
    metric_name: str,
    checkpoint_mode: str,
    score: float,
) -> None:
    metadata_path = output_dir / "best.json"
    payload = {
        "step": step,
        "metric": metric_name,
        "mode": checkpoint_mode,
        "score": score,
    }
    metadata_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _is_metric_improved(
    *,
    candidate_score: float,
    best_score: float | None,
    checkpoint_mode: str,
) -> bool:
    if best_score is None:
        return True
    if checkpoint_mode == "min":
        return candidate_score < best_score
    return candidate_score > best_score


def _save_best_checkpoint_if_needed(
    *,
    adapter,
    output_dir: Path,
    current_step: int,
    validation_metrics: dict[str, float],
    best_metric_name: str,
    best_checkpoint_mode: str,
    best_score: float | None,
    data_sampler_state: dict,
) -> float | None:
    if best_metric_name not in validation_metrics:
        raise ValueError(
            f"Validation metrics do not contain best checkpoint metric: {best_metric_name}"
        )

    candidate_score = float(validation_metrics[best_metric_name])
    if not _is_metric_improved(
        candidate_score=candidate_score,
        best_score=best_score,
        checkpoint_mode=best_checkpoint_mode,
    ):
        return best_score

    best_checkpoint_path = output_dir / "best.pt"
    adapter.save_checkpoint(
        str(best_checkpoint_path),
        data_sampler_state=data_sampler_state,
    )
    _save_best_checkpoint_metadata(
        output_dir=output_dir,
        step=current_step,
        metric_name=best_metric_name,
        checkpoint_mode=best_checkpoint_mode,
        score=candidate_score,
    )
    print(
        "[train] best checkpoint updated:"
        f" {best_checkpoint_path} ({best_metric_name}={candidate_score:.6f})"
    )
    return candidate_score


def _save_training_checkpoint(
    *,
    adapter,
    output_dir: Path,
    current_step: int,
    checkpoint_policy: str,
    data_sampler_state: dict,
) -> Path:
    latest_checkpoint = output_dir / "latest.pt"
    if checkpoint_policy != "all":
        adapter.save_checkpoint(
            str(latest_checkpoint),
            data_sampler_state=data_sampler_state,
        )
        return latest_checkpoint

    checkpoint_path = output_dir / f"step_{current_step:08d}.pt"
    adapter.save_checkpoint(
        str(checkpoint_path),
        data_sampler_state=data_sampler_state,
    )
    adapter.save_checkpoint(
        str(latest_checkpoint),
        data_sampler_state=data_sampler_state,
    )
    return checkpoint_path


def run_train(config: ExperimentConfig) -> Path:
    _validate_trainable_method(config)
    _validate_checkpoint_policy_config(config)

    seed = config.train.seed
    execution_context = ExecutionContext.create(
        device=resolve_execution_device(),
        mixed_precision=config.train.mixed_precision,
        seed=seed,
    )
    execution_context.seed_all(seed)

    if config.train.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    dataloader = build_dataloader(config, split=config.train.train_split, seed=seed)
    sampler = (
        dataloader.batch_sampler
        if isinstance(getattr(dataloader, "batch_sampler", None), ResumableBatchSampler)
        else None
    )
    adapter = build_method_adapter(config, execution_context)
    output_dir = Path(config.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_logger = TrainTensorBoardLogger(
        log_dir=output_dir / "tensorboard",
        enabled=config.train.tensorboard_enabled,
    )
    preview_generator = TrainPreviewGenerator(config=config, output_dir=output_dir)
    validation_monitor = TrainValidationMonitor(config=config, output_dir=output_dir)
    best_metric_name = None
    best_checkpoint_mode = None
    best_score = None
    if config.train.checkpoint_policy == "latest+best":
        best_metric_name = config.train.best_checkpoint_metric
        best_checkpoint_mode = _resolve_best_checkpoint_mode(
            metric_name=best_metric_name,
            checkpoint_mode=config.train.best_checkpoint_mode,
        )
        best_score = _load_best_checkpoint_score(
            output_dir=output_dir,
            metric_name=best_metric_name,
            checkpoint_mode=best_checkpoint_mode,
        )

    try:
        progress = _resume_training_if_needed(config, adapter, sampler)
        dataloader_iter = iter(dataloader)
        last_time = time.perf_counter()
        while progress.optimizer_step < config.train.max_steps:
            validation_metrics: dict[str, float] | None = None
            try:
                batch = next(dataloader_iter)
            except StopIteration:
                dataloader_iter = iter(dataloader)
                batch = next(dataloader_iter)

            result = adapter.train_step(batch)
            if sampler is not None:
                sampler.commit_next_batch()
            progress = result.progress
            if not result.did_optimizer_step:
                continue

            now = time.perf_counter()
            elapsed = max(now - last_time, 1e-12)
            last_time = now
            metrics = {
                **result.metrics,
                "throughput_optimizer_steps_per_sec": 1.0 / elapsed,
            }
            optimizer_step = result.optimizer_step

            if optimizer_step % config.train.log_every == 0:
                metric_text = ", ".join(f"{k}={v:.6f}" for k, v in metrics.items())
                print(f"[train] optimizer_step={optimizer_step} {metric_text}")
                train_logger.log_metrics(step=optimizer_step, metrics=metrics, prefix="train")

            if validation_monitor.should_run(optimizer_step):
                validation_metrics = validation_monitor.evaluate(
                    adapter=adapter,
                    step=optimizer_step,
                )
                validation_text = ", ".join(f"{k}={v:.6f}" for k, v in validation_metrics.items())
                print(f"[validation] optimizer_step={optimizer_step} {validation_text}")
                train_logger.log_metrics(
                    step=optimizer_step,
                    metrics=validation_metrics,
                    prefix="validation",
                )
                if best_metric_name is not None and best_checkpoint_mode is not None:
                    best_score = _save_best_checkpoint_if_needed(
                        adapter=adapter,
                        output_dir=output_dir,
                        current_step=optimizer_step,
                        validation_metrics=validation_metrics,
                        best_metric_name=best_metric_name,
                        best_checkpoint_mode=best_checkpoint_mode,
                        best_score=best_score,
                        data_sampler_state=sampler.state_dict() if sampler is not None else {},
                    )

            if optimizer_step % config.train.save_every == 0:
                checkpoint_path = _save_training_checkpoint(
                    adapter=adapter,
                    output_dir=output_dir,
                    current_step=optimizer_step,
                    checkpoint_policy=config.train.checkpoint_policy,
                    data_sampler_state=sampler.state_dict() if sampler is not None else {},
                )
                preview_generator.generate(adapter=adapter, step=optimizer_step)
                print(f"[train] checkpoint saved: {checkpoint_path}")
    finally:
        train_logger.close()

    adapter.save_checkpoint(
        str(output_dir / "latest.pt"),
        data_sampler_state=sampler.state_dict() if sampler is not None else {},
    )
    latest_checkpoint = output_dir / "latest.pt"
    print(f"[train] finished. latest checkpoint: {latest_checkpoint}")
    return latest_checkpoint


def main() -> None:
    parser = build_common_parser("Train mask-to-image model")
    args = parser.parse_args()
    config = load_config_from_args(args)
    run_train(config)


if __name__ == "__main__":
    main()
