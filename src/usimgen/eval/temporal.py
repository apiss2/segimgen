"""静止画と隣接フレームの変化を分離した簡易評価。"""

from __future__ import annotations

import math

import torch


def _validate_sequence(reference: torch.Tensor, generated: torch.Tensor) -> None:
    if reference.shape != generated.shape:
        raise ValueError("referenceとgeneratedのshapeが一致しません")
    if reference.ndim != 4:
        raise ValueError("画像列はTCHWテンソルである必要があります")
    if reference.shape[0] < 1:
        raise ValueError("画像列が空です")


def mean_ssim(first: torch.Tensor, second: torch.Tensor) -> float:
    """画像全体の平均・分散を使うSSIM。位置合わせ済みの簡易指標として使う。"""

    if first.shape != second.shape or first.ndim != 4:
        raise ValueError("SSIM入力は同じshapeのBCHWテンソルである必要があります")
    first = first.float().clamp(0.0, 1.0)
    second = second.float().clamp(0.0, 1.0)
    reduce_dims = (1, 2, 3)
    mean_first = first.mean(dim=reduce_dims)
    mean_second = second.mean(dim=reduce_dims)
    centered_first = first - mean_first[:, None, None, None]
    centered_second = second - mean_second[:, None, None, None]
    variance_first = centered_first.square().mean(dim=reduce_dims)
    variance_second = centered_second.square().mean(dim=reduce_dims)
    covariance = (centered_first * centered_second).mean(dim=reduce_dims)
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2.0 * mean_first * mean_second + c1) * (2.0 * covariance + c2)
    denominator = (mean_first.square() + mean_second.square() + c1) * (
        variance_first + variance_second + c2
    )
    return float((numerator / denominator.clamp_min(torch.finfo(torch.float32).eps)).mean().item())


def mean_psnr(first: torch.Tensor, second: torch.Tensor) -> float:
    if first.shape != second.shape or first.ndim != 4:
        raise ValueError("PSNR入力は同じshapeのBCHWテンソルである必要があります")
    mse = (first.float() - second.float()).square().mean(dim=(1, 2, 3))
    values = torch.where(
        mse == 0,
        torch.full_like(mse, float("inf")),
        10.0 * torch.log10(1.0 / mse.clamp_min(torch.finfo(torch.float32).eps)),
    )
    return float(values.mean().item())


def _mean_abs_difference(sequence: torch.Tensor) -> float:
    if sequence.shape[0] < 2:
        return math.nan
    return float((sequence[1:] - sequence[:-1]).abs().mean().item())


def _mean_adjacent_ssim(sequence: torch.Tensor) -> float:
    if sequence.shape[0] < 2:
        return math.nan
    return mean_ssim(sequence[:-1], sequence[1:])


def build_basic_temporal_metrics(
    reference: torch.Tensor,
    generated: torch.Tensor,
) -> dict[str, float]:
    """平均輝度、隣接差分、SSIM、差分誤差をまとめて返す。"""

    _validate_sequence(reference, generated)
    reference = reference.float().clamp(0.0, 1.0)
    generated = generated.float().clamp(0.0, 1.0)
    reference_diff = reference[1:] - reference[:-1]
    generated_diff = generated[1:] - generated[:-1]
    return {
        "reference_mean_brightness": float(reference.mean().item()),
        "generated_mean_brightness": float(generated.mean().item()),
        "reference_adjacent_mean_abs_diff": _mean_abs_difference(reference),
        "generated_adjacent_mean_abs_diff": _mean_abs_difference(generated),
        "reference_adjacent_ssim": _mean_adjacent_ssim(reference),
        "generated_adjacent_ssim": _mean_adjacent_ssim(generated),
        "frame_difference_abs_error": (
            float((generated_diff - reference_diff).abs().mean().item())
            if reference.shape[0] >= 2
            else math.nan
        ),
    }
