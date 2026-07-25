from dataclasses import dataclass, field

import numpy as np
import torch

from usimgen.eval.clip_similarity import compute_clip_similarity
from usimgen.eval.fid import compute_fid_activations, compute_fid_from_activations
from usimgen.eval.lpips import compute_lpips

SUPPORTED_EVAL_METRICS = frozenset({"fid", "lpips", "clip_similarity"})


@dataclass
class PairedMetricAccumulator:
    requested_metrics: set[str]
    device: torch.device
    clip_model_name_or_path: str
    _count: int = field(default=0, init=False)
    _lpips_weighted_sum: float = field(default=0.0, init=False)
    _clip_weighted_sum: float = field(default=0.0, init=False)
    _real_activations: list[np.ndarray] = field(default_factory=list, init=False)
    _generated_activations: list[np.ndarray] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        unsupported = self.requested_metrics.difference(SUPPORTED_EVAL_METRICS)
        if unsupported:
            unsupported_labels = ", ".join(sorted(unsupported))
            raise ValueError(f"Unsupported metric: {unsupported_labels}")

    def update(self, *, real_batch: torch.Tensor, generated_batch: torch.Tensor) -> None:
        if real_batch.shape != generated_batch.shape:
            raise ValueError("real_batch and generated_batch must have the same shape")
        if real_batch.ndim != 4:
            raise ValueError("real_batch and generated_batch must be BCHW tensors")

        real_batch_device = real_batch.to(device=self.device, dtype=torch.float32)
        generated_batch_device = generated_batch.to(device=self.device, dtype=torch.float32)
        batch_size = int(generated_batch.shape[0])

        if "lpips" in self.requested_metrics:
            self._lpips_weighted_sum += (
                compute_lpips(real_batch_device, generated_batch_device) * batch_size
            )

        if "clip_similarity" in self.requested_metrics:
            self._clip_weighted_sum += (
                compute_clip_similarity(
                    real_batch_device,
                    generated_batch_device,
                    device=self.device,
                    model_name_or_path=self.clip_model_name_or_path,
                )
                * batch_size
            )

        if "fid" in self.requested_metrics:
            self._real_activations.append(
                compute_fid_activations(real_batch_device, device=self.device)
            )
            self._generated_activations.append(
                compute_fid_activations(generated_batch_device, device=self.device)
            )

        self._count += batch_size

    def finalize(self) -> dict[str, float]:
        if self._count == 0:
            raise ValueError("No samples were accumulated for metric computation")

        results: dict[str, float] = {}
        if "lpips" in self.requested_metrics:
            results["lpips"] = self._lpips_weighted_sum / self._count

        if "clip_similarity" in self.requested_metrics:
            results["clip_similarity"] = self._clip_weighted_sum / self._count

        if "fid" in self.requested_metrics:
            results["fid"] = compute_fid_from_activations(
                np.concatenate(self._real_activations, axis=0),
                np.concatenate(self._generated_activations, axis=0),
            )

        return results
