from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

MixedPrecision = Literal["no", "fp16", "bf16"]


def resolve_execution_device() -> torch.device:
    """単一プロセスで使用する実行デバイスを一度だけ決定する。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def supports_bf16(device: torch.device | str) -> bool:
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda":
        return torch.cuda.is_bf16_supported()
    if resolved_device.type == "cpu":
        cpu_bf16_check = getattr(torch.cpu, "_is_avx512_bf16_supported", None)
        return bool(cpu_bf16_check is not None and cpu_bf16_check())
    return False


@dataclass(slots=True)
class ExecutionContext:
    """学習と推論で共有するデバイス・精度・乱数の実行環境。"""

    device: torch.device
    mixed_precision: MixedPrecision
    generator: torch.Generator
    scaler: torch.amp.GradScaler

    @classmethod
    def create(
        cls,
        *,
        device: torch.device | str,
        mixed_precision: MixedPrecision,
        seed: int | None,
    ) -> "ExecutionContext":
        resolved_device = torch.device(device)
        cls._validate_mixed_precision(
            device=resolved_device,
            mixed_precision=mixed_precision,
        )
        generator = torch.Generator(device=resolved_device)
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=mixed_precision == "fp16",
        )
        return cls(
            device=resolved_device,
            mixed_precision=mixed_precision,
            generator=generator,
            scaler=scaler,
        )

    @staticmethod
    def _validate_mixed_precision(
        *,
        device: torch.device,
        mixed_precision: MixedPrecision,
    ) -> None:
        if mixed_precision == "no":
            return
        if mixed_precision == "fp16":
            if device.type != "cuda":
                raise ValueError("mixed_precision: fp16はCUDAデバイスでのみ使用できます")
            return
        if mixed_precision == "bf16":
            if supports_bf16(device):
                return
            raise ValueError(f"{device.type}デバイスはbf16自動型変換に対応していません")
        raise ValueError(f"未対応のmixed_precisionです: {mixed_precision}")

    @property
    def autocast_dtype(self) -> torch.dtype | None:
        if self.mixed_precision == "fp16":
            return torch.float16
        if self.mixed_precision == "bf16":
            return torch.bfloat16
        return None

    @property
    def model_compute_dtype(self) -> torch.dtype:
        return self.autocast_dtype or torch.float32

    def autocast(self) -> AbstractContextManager:
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=self.mixed_precision != "no",
        )

    @staticmethod
    def metric_value(value: torch.Tensor) -> float:
        return float(value.detach().to(device="cpu", dtype=torch.float32).item())

    def seed_all(self, seed: int | None) -> None:
        if seed is None:
            return
        import random

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        self.generator.manual_seed(seed)
