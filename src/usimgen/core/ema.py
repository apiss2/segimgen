"""モデルの指数移動平均を管理する。"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch


class ModuleEMA:
    def __init__(self, *, decay: float, enabled: bool) -> None:
        self.decay = float(decay)
        self.enabled = bool(enabled)
        self._shadow: dict[str, torch.Tensor] = {}
        self._backup: dict[str, torch.Tensor] | None = None

    def initialize(self, model: torch.nn.Module) -> None:
        if not self.enabled:
            return
        self._shadow = {
            key: value.detach().to(dtype=torch.float32).clone()
            for key, value in model.state_dict().items()
            if torch.is_floating_point(value)
        }

    def update(self, model: torch.nn.Module) -> None:
        if not self.enabled:
            return
        if len(self._shadow) == 0:
            raise ValueError("EMA is enabled but not initialized")

        model_state = model.state_dict()
        for key, shadow_value in self._shadow.items():
            model_value = (
                model_state[key]
                .detach()
                .to(
                    device=shadow_value.device,
                    dtype=torch.float32,
                )
            )
            self._shadow[key] = shadow_value.mul(self.decay).add(
                model_value, alpha=1.0 - self.decay
            )

    def apply(self, model: torch.nn.Module) -> None:
        if not self.enabled:
            return
        if len(self._shadow) == 0:
            raise ValueError("EMA is enabled but no shadow weights are available")

        model_state = model.state_dict()
        self._backup = {key: model_state[key].detach().clone() for key in self._shadow}
        for key, shadow_value in self._shadow.items():
            model_value = model_state[key]
            model_state[key] = shadow_value.detach().to(
                device=model_value.device,
                dtype=model_value.dtype,
            )
        model.load_state_dict(model_state)

    def restore(self, model: torch.nn.Module) -> None:
        if not self.enabled:
            return
        if self._backup is None:
            return

        model_state = model.state_dict()
        for key, backup_value in self._backup.items():
            model_state[key] = backup_value
        model.load_state_dict(model_state)
        self._backup = None

    @contextmanager
    def average_parameters(
        self,
        model: torch.nn.Module,
        *,
        enabled: bool = True,
    ) -> Iterator[None]:
        """指定期間だけEMAパラメーターを適用し、終了時に必ず復元する。"""
        should_apply = self.enabled and enabled
        if should_apply and self._backup is not None:
            raise RuntimeError("EMAパラメーターの適用範囲は入れ子にできません")

        try:
            if should_apply:
                self.apply(model)
            yield
        finally:
            if should_apply:
                self.restore(model)

    def to_checkpoint(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "decay": self.decay,
            "shadow": {key: value.detach().cpu() for key, value in self._shadow.items()},
        }

    def load_from_checkpoint(
        self,
        checkpoint: Mapping[str, Any],
        *,
        device: torch.device | str | None = None,
    ) -> None:
        if not self.enabled:
            return
        if "ema" not in checkpoint:
            raise ValueError("EMA is enabled but checkpoint does not contain 'ema'")

        ema_payload = checkpoint["ema"]
        if not isinstance(ema_payload, dict) or "shadow" not in ema_payload:
            raise ValueError("Invalid EMA payload in checkpoint")

        shadow = ema_payload["shadow"]
        if not isinstance(shadow, dict):
            raise ValueError("EMA shadow must be dict")

        self._shadow = {}
        for key, value in shadow.items():
            if not isinstance(value, torch.Tensor):
                continue

            tensor = value.detach().to(dtype=torch.float32).clone()
            if device is not None:
                tensor = tensor.to(device=device)
            self._shadow[key] = tensor

        if len(self._shadow) == 0:
            raise ValueError("EMA shadow is empty in checkpoint")
