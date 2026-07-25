import pytest
import torch
from torch.utils.data import TensorDataset

from usimgen.data.builder import ResumableBatchSampler


def _dataset(size: int) -> TensorDataset:
    return TensorDataset(torch.arange(size))


def test_resumable_batch_sampler_restores_exact_next_batch() -> None:
    sampler = ResumableBatchSampler(
        _dataset(9),
        batch_size=3,
        drop_last=True,
        seed=123,
    )
    iterator = iter(sampler)
    first = next(iterator)
    sampler.commit_next_batch()
    expected_next = next(iterator)

    restored = ResumableBatchSampler(
        _dataset(9),
        batch_size=3,
        drop_last=True,
        seed=999,
    )
    restored.load_state_dict(sampler.state_dict())
    actual_next = next(iter(restored))

    assert first != expected_next
    assert actual_next == expected_next


def test_resumable_batch_sampler_tracks_epoch_permutation_position_and_generator() -> None:
    sampler = ResumableBatchSampler(
        _dataset(5),
        batch_size=2,
        drop_last=True,
        seed=7,
    )
    batches = list(iter(sampler))
    for _ in batches:
        sampler.commit_next_batch()
    state = sampler.state_dict()

    assert state["epoch"] == 0
    assert state["next_position"] == 4
    assert state["permutation"].shape == (5,)
    assert isinstance(state["generator_state"], torch.Tensor)

    next_epoch_first = next(iter(sampler))
    assert sampler.epoch == 1
    assert len(next_epoch_first) == 2


@pytest.mark.parametrize(
    ("saved_batch_size", "saved_drop_last"),
    [(3, True), (2, False)],
)
def test_resumable_batch_sampler_rejects_incompatible_loader_settings(
    saved_batch_size: int,
    saved_drop_last: bool,
) -> None:
    sampler = ResumableBatchSampler(
        _dataset(6),
        batch_size=2,
        drop_last=True,
        seed=1,
    )
    state = sampler.state_dict()
    state["batch_size"] = saved_batch_size
    state["drop_last"] = saved_drop_last

    restored = ResumableBatchSampler(
        _dataset(6),
        batch_size=2,
        drop_last=True,
        seed=1,
    )
    with pytest.raises(ValueError, match="batch_size|drop_last"):
        restored.load_state_dict(state)


def test_resumable_batch_sampler_rejects_missing_state_item() -> None:
    sampler = ResumableBatchSampler(
        _dataset(4),
        batch_size=2,
        drop_last=True,
        seed=1,
    )
    state = sampler.state_dict()
    del state["permutation"]

    with pytest.raises(ValueError, match="permutation"):
        sampler.load_state_dict(state)
