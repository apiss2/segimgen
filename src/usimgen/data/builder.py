import random
from collections import deque
from collections.abc import Iterator, Sized
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from usimgen.config.schema import ExperimentConfig
from usimgen.data.registry import ensure_builtin_datasets_registered, get_dataset_factory


class ResumableBatchSampler(Sampler[list[int]]):
    """先読みと処理完了位置を分離して、次のバッチを厳密に再開する。"""

    def __init__(
        self,
        dataset: Sized,
        *,
        batch_size: int,
        drop_last: bool,
        seed: int,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_sizeは1以上である必要があります")
        self.dataset_size = len(dataset)
        if self.dataset_size <= 0:
            raise ValueError("学習データセットは1件以上必要です")
        if drop_last and self.dataset_size < batch_size:
            raise ValueError("drop_last=Trueではデータ件数をbatch_size以上にしてください")
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)
        self.epoch = 0
        self.permutation = torch.randperm(self.dataset_size, generator=self.generator)
        self.next_position = 0
        self._issued_position = 0
        self._issued_batch_ends: deque[int] = deque()

    @property
    def _usable_size(self) -> int:
        if self.drop_last:
            return self.dataset_size - self.dataset_size % self.batch_size
        return self.dataset_size

    def __len__(self) -> int:
        if self.drop_last:
            return self.dataset_size // self.batch_size
        return (self.dataset_size + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        if self.next_position >= self._usable_size:
            self.epoch += 1
            self.permutation = torch.randperm(
                self.dataset_size,
                generator=self.generator,
            )
            self.next_position = 0
            self._issued_position = 0
            self._issued_batch_ends.clear()
        elif self._issued_position < self.next_position:
            self._issued_position = self.next_position

        while self._issued_position < self._usable_size:
            end = min(self._issued_position + self.batch_size, self._usable_size)
            batch = self.permutation[self._issued_position : end].tolist()
            self._issued_position = end
            self._issued_batch_ends.append(end)
            yield batch

    def commit_next_batch(self) -> None:
        if not self._issued_batch_ends:
            raise RuntimeError("確定できる発行済みバッチがありません")
        self.next_position = self._issued_batch_ends.popleft()

    def state_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "permutation": self.permutation.detach().cpu(),
            "next_position": self.next_position,
            "generator_state": self.generator.get_state(),
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "drop_last": self.drop_last,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        required = {
            "epoch",
            "permutation",
            "next_position",
            "generator_state",
            "dataset_size",
            "batch_size",
            "drop_last",
        }
        missing = required - set(state)
        if missing:
            raise ValueError(
                "data_sampler_stateの必須項目がありません: " + ", ".join(sorted(missing))
            )
        if int(state["dataset_size"]) != self.dataset_size:
            raise ValueError("再開時のデータセット件数がチェックポイントと一致しません")
        if int(state["batch_size"]) != self.batch_size:
            raise ValueError("再開時のbatch_sizeがチェックポイントと一致しません")
        if bool(state["drop_last"]) != self.drop_last:
            raise ValueError("再開時のdrop_lastがチェックポイントと一致しません")
        permutation = state["permutation"]
        if not isinstance(permutation, torch.Tensor):
            raise ValueError("data_sampler_state.permutationはTensorである必要があります")
        permutation = permutation.detach().cpu().to(dtype=torch.int64)
        if permutation.shape != (self.dataset_size,):
            raise ValueError("data_sampler_state.permutationの形状が不正です")
        if not torch.equal(
            torch.sort(permutation).values,
            torch.arange(self.dataset_size),
        ):
            raise ValueError("data_sampler_state.permutationが順列ではありません")
        next_position = int(state["next_position"])
        if not 0 <= next_position <= self._usable_size:
            raise ValueError("data_sampler_state.next_positionが範囲外です")
        self.epoch = int(state["epoch"])
        self.permutation = permutation
        self.next_position = next_position
        self._issued_position = next_position
        self._issued_batch_ends.clear()
        self.generator.set_state(state["generator_state"])


def get_resumable_batch_sampler(dataloader: DataLoader) -> ResumableBatchSampler:
    sampler = dataloader.batch_sampler
    if not isinstance(sampler, ResumableBatchSampler):
        raise TypeError("学習DataLoaderにはResumableBatchSamplerが必要です")
    return sampler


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

    batch_size = batch_size_override or config.data.batch_size
    shuffle = split == "train" if shuffle_override is None else shuffle_override
    drop_last = split == "train" if drop_last_override is None else drop_last_override
    if split == "train" and shuffle:
        if seed is None:
            raise ValueError("再開可能な学習DataLoaderにはseedが必要です")
        batch_sampler = ResumableBatchSampler(
            dataset,
            batch_size=batch_size,
            drop_last=drop_last,
            seed=seed,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=config.data.num_workers,
            pin_memory=True,
            generator=generator,
            worker_init_fn=worker_init_fn,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.data.num_workers,
        pin_memory=True,
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=worker_init_fn,
    )
