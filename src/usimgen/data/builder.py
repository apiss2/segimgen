import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from usimgen.config.schema import ExperimentConfig
from usimgen.data.registry import ensure_builtin_datasets_registered, get_dataset_factory


def build_dataloader(
    config: ExperimentConfig,
    split: str,
    *,
    seed: int | None = None,
    batch_size_override: int | None = None,
    shuffle_override: bool | None = None,
    drop_last_override: bool | None = None,
) -> DataLoader:
    ensure_builtin_datasets_registered()
    dataset_factory = get_dataset_factory(config.data.dataset)
    dataset = dataset_factory(config.data, split)

    generator = None
    worker_init_fn = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

        def _worker_init_fn(worker_id: int) -> None:
            worker_seed = seed + worker_id
            random.seed(worker_seed)
            np.random.seed(worker_seed)
            torch.manual_seed(worker_seed)

        worker_init_fn = _worker_init_fn

    return DataLoader(
        dataset,
        batch_size=batch_size_override or config.data.batch_size,
        shuffle=split == "train" if shuffle_override is None else shuffle_override,
        num_workers=config.data.num_workers,
        pin_memory=True,
        drop_last=split == "train" if drop_last_override is None else drop_last_override,
        generator=generator,
        worker_init_fn=worker_init_fn,
    )
