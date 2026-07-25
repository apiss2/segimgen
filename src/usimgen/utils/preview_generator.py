from collections.abc import Iterator, Mapping
from pathlib import Path

import torch

from usimgen.config.schema import ExperimentConfig
from usimgen.core.interfaces import MethodAdapter
from usimgen.data.builder import build_dataloader
from usimgen.utils.visualization import compose_preview_panels, save_preview_panels


class TrainPreviewGenerator:
    def __init__(self, *, config: ExperimentConfig, output_dir: Path) -> None:
        self.enabled = config.train.preview_enabled
        self.use_ema = config.train.preview_use_ema
        self.num_samples = config.train.preview_num_samples
        self.seed = config.train.preview_seed
        self.preview_dir = output_dir / "preview"

        self._iterator: Iterator[Mapping[str, torch.Tensor]] | None = None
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

    def _next_batch(self) -> Mapping[str, torch.Tensor]:
        if self._iterator is None or self._dataloader is None:
            raise ValueError("preview generator is not initialized")
        try:
            return next(self._iterator)
        except StopIteration:
            self._iterator = iter(self._dataloader)
            return next(self._iterator)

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

    def generate(self, *, adapter: MethodAdapter, step: int) -> None:
        if not self.enabled:
            return

        batch = self._slice_batch(self._next_batch(), num_samples=self.num_samples)
        for key in ("semantic_map", "mask_index", "image"):
            if key not in batch:
                raise ValueError(f"preview batch must contain key '{key}'")

        cpu_rng_state = torch.random.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        try:
            outputs = adapter.infer(batch, use_ema=self.use_ema)
        finally:
            torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)

        if "generated_image" not in outputs:
            raise ValueError("infer output must contain key 'generated_image'")

        panels = compose_preview_panels(
            semantic_map=batch["semantic_map"],
            generated_image=outputs["generated_image"],
            mask_index=batch["mask_index"],
            reference_image=batch["image"],
        )
        save_preview_panels(panels=panels, output_dir=self.preview_dir / f"step_{step:08d}")
