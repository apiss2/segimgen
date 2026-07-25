import pytest
import torch

from usimgen.infer.noise import resolve_initial_noise


def test_resolve_initial_noise_uses_external_tensor() -> None:
    initial_noise = torch.arange(12, dtype=torch.float64).reshape(1, 3, 2, 2)

    resolved = resolve_initial_noise(
        initial_noise,
        shape=(1, 3, 2, 2),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert resolved.dtype == torch.float32
    assert torch.equal(resolved, initial_noise.float())


def test_resolve_initial_noise_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError, match="initial_noise の形状が不正です"):
        resolve_initial_noise(
            torch.zeros(1, 3, 2, 2),
            shape=(1, 4, 2, 2),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
