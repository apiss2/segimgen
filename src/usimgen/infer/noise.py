from collections.abc import Sequence

import torch


def resolve_initial_noise(
    initial_noise: torch.Tensor | None,
    *,
    shape: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """外部ノイズを検証して配置し、未指定時だけ新しいノイズを生成する。"""
    expected_shape = tuple(shape)
    if initial_noise is None:
        return torch.randn(
            expected_shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )

    if tuple(initial_noise.shape) != expected_shape:
        raise ValueError(
            f"initial_noise の形状が不正です: expected={expected_shape}, "
            f"actual={tuple(initial_noise.shape)}"
        )
    return initial_noise.to(device=device, dtype=dtype)
