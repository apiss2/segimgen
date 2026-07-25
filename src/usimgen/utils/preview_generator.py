from collections.abc import Iterator
from pathlib import Path

import torch

from usimgen.config.schema import ExperimentConfig
from usimgen.core.interfaces import Batch, MethodAdapter, slice_batch
from usimgen.data.builder import build_dataloader
from usimgen.utils.visualization import compose_preview_panels, save_preview_panels


class TrainPreviewGenerator:
    def __init__(self, *, config: ExperimentConfig, output_dir: Path) -> None:
        self.enabled = config.train.preview_enabled
        self.use_ema = config.train.preview_use_ema
        self.num_samples = config.train.preview_num_samples
        self.seed = config.train.preview_seed
        self.preview_dir = output_dir / "preview"

        self._iterator: Iterator[Batch] | None = None
        self._dataloader = None

        if not self.enabled:
            return
        if self.num_samples < 1:
            raise ValueError("train.preview_num_samples must be >= 1")

        self._dataloader = build_dataloader(
            config,
            split=config.train.preview_split,
            seed=config.train.preview_seed,
        )
        self._iterator = iter(self._dataloader)

    def _next_batch(self) -> Batch:
        if self._iterator is None or self._dataloader is None:
            raise ValueError("preview generator is not initialized")
        try:
            return next(self._iterator)
        except StopIteration:
            self._iterator = iter(self._dataloader)
            return next(self._iterator)

    def generate(self, *, adapter: MethodAdapter, step: int) -> None:
        if not self.enabled:
            return

        batch = slice_batch(self._next_batch(), self.num_samples)
        for key in ("semantic_map", "mask_index", "image"):
            if key not in batch:
                raise ValueError(f"preview batch must contain key '{key}'")

        cpu_rng_state = torch.random.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        execution_context = getattr(adapter, "execution_context", None)
        execution_rng_state = (
            execution_context.generator.get_state() if execution_context is not None else None
        )
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        if execution_context is not None:
            execution_context.generator.manual_seed(self.seed)

        try:
            outputs = adapter.infer(batch, use_ema=self.use_ema)
        finally:
            torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)
            if execution_rng_state is not None:
                execution_context.generator.set_state(execution_rng_state)

        if "generated_image" not in outputs:
            raise ValueError("infer output must contain key 'generated_image'")

        semantic_map = batch["semantic_map"]
        mask_index = batch["mask_index"]
        reference_image = batch["image"]
        if not all(
            isinstance(value, torch.Tensor) for value in (semantic_map, mask_index, reference_image)
        ):
            raise TypeError("preview用の画像とマスクはテンソルである必要があります")

        panels = compose_preview_panels(
            semantic_map=semantic_map,
            generated_image=outputs["generated_image"],
            mask_index=mask_index,
            reference_image=reference_image,
        )
        save_preview_panels(panels=panels, output_dir=self.preview_dir / f"step_{step:08d}")
