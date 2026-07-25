import json
from collections.abc import Mapping
from pathlib import Path

import torch

from usimgen.config.schema import ExperimentConfig
from usimgen.core.interfaces import MethodAdapter
from usimgen.data.builder import build_dataloader
from usimgen.eval.fid import resolve_fid_device
from usimgen.eval.paired_metrics import SUPPORTED_EVAL_METRICS, PairedMetricAccumulator


class TrainValidationMonitor:
    def __init__(self, *, config: ExperimentConfig, output_dir: Path) -> None:
        self.enabled = int(config.train.validation_every) > 0
        self.every = int(config.train.validation_every)
        self.split = config.train.validation_split
        self.seed = int(config.train.validation_seed)
        self.batch_size = max(1, int(config.train.validation_batch_size))
        self.num_loss_batches = max(1, int(config.train.validation_num_loss_batches))
        self.num_samples = max(0, int(config.train.validation_num_samples))
        self.metrics = set(config.train.validation_metrics)
        self.use_ema = bool(config.train.validation_use_ema)
        self.clip_model_name_or_path = config.train.validation_clip_model_name_or_path
        self.validation_dir = output_dir / "validation"
        self._config = config

        unsupported = self.metrics.difference(SUPPORTED_EVAL_METRICS)
        if unsupported:
            unsupported_labels = ", ".join(sorted(unsupported))
            raise ValueError(f"Unsupported validation metric: {unsupported_labels}")

        if "fid" in self.metrics and self.num_samples < 2:
            raise ValueError("train.validation_num_samples must be >= 2 when fid is enabled")

    def should_run(self, step: int) -> bool:
        return self.enabled and step > 0 and step % self.every == 0

    @staticmethod
    def _slice_batch(
        batch: Mapping[str, torch.Tensor],
        *,
        num_samples: int,
    ) -> dict[str, torch.Tensor]:
        sliced: dict[str, torch.Tensor] = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor) and value.shape[0] > num_samples:
                sliced[key] = value[:num_samples]
            else:
                sliced[key] = value
        return sliced

    @staticmethod
    def _resolve_batch_size(batch: Mapping[str, torch.Tensor]) -> int:
        for value in batch.values():
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                return int(value.shape[0])
        raise ValueError("validation batch must contain at least one batched tensor")

    def _build_dataloader(self):
        return build_dataloader(
            self._config,
            split=self.split,
            seed=self.seed,
            batch_size_override=self.batch_size,
        )

    def _compute_loss_metrics(self, adapter: MethodAdapter) -> dict[str, float]:
        weighted_sums: dict[str, float] = {}
        total_count = 0

        for index, batch in enumerate(self._build_dataloader()):
            if index >= self.num_loss_batches:
                break
            batch_metrics = adapter.validation_step(batch)
            batch_size = self._resolve_batch_size(batch)
            total_count += batch_size
            for key, value in batch_metrics.items():
                weighted_sums[key] = weighted_sums.get(key, 0.0) + float(value) * batch_size

        if total_count == 0:
            raise ValueError("Validation dataloader yielded no batches")

        return {key: value / total_count for key, value in weighted_sums.items()}

    def _compute_generation_metrics(self, adapter: MethodAdapter) -> dict[str, float]:
        if not self.metrics or self.num_samples <= 0:
            return {}

        accumulator = PairedMetricAccumulator(
            requested_metrics=self.metrics,
            device=resolve_fid_device(),
            clip_model_name_or_path=self.clip_model_name_or_path,
        )
        remaining = self.num_samples

        for batch in self._build_dataloader():
            if remaining <= 0:
                break
            sliced = self._slice_batch(batch, num_samples=remaining)
            outputs = adapter.infer(sliced, use_ema=self.use_ema)
            if "generated_image" not in outputs:
                raise ValueError("infer output must contain key 'generated_image'")

            generated = ((outputs["generated_image"] + 1.0) / 2.0).clamp(0.0, 1.0)
            real = ((sliced["image"] + 1.0) / 2.0).clamp(0.0, 1.0)
            accumulator.update(real_batch=real, generated_batch=generated)
            remaining -= int(generated.shape[0])

        return accumulator.finalize()

    def _save_metrics(self, *, step: int, metrics: dict[str, float]) -> None:
        self.validation_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = self.validation_dir / f"step_{step:08d}.json"
        payload = {"step": step, **metrics}
        metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def evaluate(self, *, adapter: MethodAdapter, step: int) -> dict[str, float]:
        if not self.enabled:
            return {}

        cpu_rng_state = torch.random.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        try:
            metrics = self._compute_loss_metrics(adapter)
            metrics.update(self._compute_generation_metrics(adapter))
        finally:
            torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)

        self._save_metrics(step=step, metrics=metrics)
        return metrics
