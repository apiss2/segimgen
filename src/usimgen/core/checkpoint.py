"""学習・推論チェックポイントを共通形式で保存、復元する。"""

import hashlib
import json
import os
import random
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import nn

from usimgen.config.schema import ExperimentConfig

CHECKPOINT_FORMAT_VERSION = 1
_NON_MODEL_METHOD_SETTINGS = {
    "drop_rate",
    "guidance_scale",
    "conditioning_scale",
    "ema_use_for_infer",
}

_INFERENCE_REQUIRED_KEYS = {
    "format_version",
    "method_name",
    "experiment_config",
    "model_config",
    "model_config_hash",
    "model_modules",
    "ema",
    "method_extra_state",
}
_TRAINING_REQUIRED_KEYS = _INFERENCE_REQUIRED_KEYS | {
    "optimizer",
    "optimization_state",
    "precision_state",
    "micro_step",
    "optimizer_step",
    "samples_seen",
    "python_random_state",
    "numpy_random_state",
    "torch_cpu_rng_state",
    "torch_cuda_rng_states",
    "data_sampler_state",
}


class CheckpointStateProvider(Protocol):
    config: ExperimentConfig
    optimizer: torch.optim.Optimizer
    optimization: Any
    execution_context: Any
    ema: Any

    def checkpoint_method_name(self) -> str: ...

    def checkpoint_model_config(self) -> dict[str, Any]: ...

    def checkpoint_model_modules(self) -> Mapping[str, nn.Module]: ...

    def checkpoint_method_extra_state(self) -> dict[str, Any]: ...

    def load_checkpoint_method_extra_state(
        self,
        state: Mapping[str, Any],
        *,
        load_training_state: bool,
    ) -> None: ...


def _json_compatible_config(config: ExperimentConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")


def build_model_config(
    config: ExperimentConfig,
    *,
    method_name: str | None = None,
) -> dict[str, Any]:
    method_settings = config.method.model_dump(
        mode="json",
        exclude={
            "name",
            "prior_type",
            "prior_stats_path",
            "prior_diffusion_step",
            *_NON_MODEL_METHOD_SETTINGS,
        },
    )
    vae_identifier = {
        key: method_settings[key]
        for key in sorted(method_settings)
        if "vae" in key.lower() or "pretrained_model_name_or_path" in key or "fixed_context" in key
    }
    return {
        "method_name": method_name or config.method.name,
        "method_params": dict(sorted(method_settings.items())),
        "image_size": config.data.image_size,
        "num_classes": config.data.num_classes,
        "image_channels": config.data.image_channels,
        "vae_identifier": vae_identifier,
    }


def _model_config_hash(model_config: Mapping[str, Any]) -> str:
    serialized = json.dumps(
        model_config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _model_config_for_compatibility(
    model_config: Mapping[str, Any],
) -> dict[str, Any]:
    normalized = dict(model_config)
    method_params = normalized.get("method_params")
    if isinstance(method_params, Mapping):
        normalized["method_params"] = {
            key: value
            for key, value in method_params.items()
            if key not in _NON_MODEL_METHOD_SETTINGS
        }
    return normalized


def _python_random_state_to_safe(state: tuple[Any, ...]) -> list[Any]:
    version, internal_state, gaussian = state
    return [int(version), [int(value) for value in internal_state], gaussian]


def _safe_to_python_random_state(state: Any) -> tuple[Any, ...]:
    if not isinstance(state, list) or len(state) != 3:
        raise ValueError("python_random_stateが不正です")
    return (int(state[0]), tuple(int(value) for value in state[1]), state[2])


def _numpy_random_state_to_safe(state: tuple[Any, ...]) -> dict[str, Any]:
    bit_generator, values, position, has_gauss, cached_gaussian = state
    return {
        "bit_generator": str(bit_generator),
        "state": torch.from_numpy(np.asarray(values, dtype=np.uint32).astype(np.int64, copy=True)),
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _safe_to_numpy_random_state(state: Any) -> tuple[Any, ...]:
    required = {
        "bit_generator",
        "state",
        "position",
        "has_gauss",
        "cached_gaussian",
    }
    if not isinstance(state, dict) or set(state) != required:
        raise ValueError("numpy_random_stateが不正です")
    values = state["state"]
    if not isinstance(values, torch.Tensor):
        raise ValueError("numpy_random_state.stateはTensorである必要があります")
    return (
        str(state["bit_generator"]),
        values.detach().cpu().numpy().astype(np.uint32, copy=True),
        int(state["position"]),
        int(state["has_gauss"]),
        float(state["cached_gaussian"]),
    )


class CheckpointManager:
    def __init__(self, provider: CheckpointStateProvider) -> None:
        self.provider = provider

    def save(
        self,
        checkpoint_path: str | Path,
        *,
        data_sampler_state: Mapping[str, Any] | None = None,
    ) -> None:
        if not self.provider.optimization.is_accumulation_complete():
            raise ValueError("チェックポイントはオプティマイザー更新完了後だけ保存できます")
        progress = self.provider.optimization.get_training_progress()
        model_config = self.provider.checkpoint_model_config()
        payload = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "method_name": self.provider.checkpoint_method_name(),
            "experiment_config": _json_compatible_config(self.provider.config),
            "model_config": model_config,
            "model_config_hash": _model_config_hash(model_config),
            "model_modules": {
                name: module.state_dict()
                for name, module in self.provider.checkpoint_model_modules().items()
            },
            "optimizer": self.provider.optimizer.state_dict(),
            "optimization_state": self.provider.optimization.optimization_state_dict(),
            "ema": self.provider.ema.to_checkpoint(),
            "precision_state": self.provider.optimization.precision_state_dict(),
            "micro_step": progress.micro_step,
            "optimizer_step": progress.optimizer_step,
            "samples_seen": progress.samples_seen,
            "python_random_state": _python_random_state_to_safe(random.getstate()),
            "numpy_random_state": _numpy_random_state_to_safe(np.random.get_state()),
            "torch_cpu_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_states": [
                state.detach().cpu() for state in torch.cuda.get_rng_state_all()
            ],
            "data_sampler_state": dict(data_sampler_state or {}),
            "method_extra_state": self.provider.checkpoint_method_extra_state(),
        }
        self._atomic_save(payload, Path(checkpoint_path))

    @staticmethod
    def _atomic_save(payload: dict[str, Any], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        os.close(file_descriptor)
        temporary_path = Path(temporary_name)
        try:
            torch.save(payload, temporary_path)
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def load(
        self,
        checkpoint_path: str | Path,
        *,
        load_training_state: bool,
    ) -> dict[str, Any] | None:
        checkpoint = torch.load(
            Path(checkpoint_path),
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError("チェックポイントのルートは辞書である必要があります")
        self._validate(checkpoint, load_training_state=load_training_state)

        model_modules = checkpoint["model_modules"]
        for name, module in self.provider.checkpoint_model_modules().items():
            if name not in model_modules:
                raise ValueError(f"model_modulesに必須モジュール'{name}'がありません")
            module.load_state_dict(model_modules[name])

        self.provider.ema.load_from_checkpoint(
            checkpoint,
            device=self.provider.execution_context.device if load_training_state else None,
        )
        self.provider.load_checkpoint_method_extra_state(
            checkpoint["method_extra_state"],
            load_training_state=load_training_state,
        )
        if not load_training_state:
            return None

        self.provider.optimizer.load_state_dict(checkpoint["optimizer"])
        self.provider.optimization.load_optimization_state_dict(
            checkpoint["optimization_state"],
            micro_step=int(checkpoint["micro_step"]),
            optimizer_step=int(checkpoint["optimizer_step"]),
            samples_seen=int(checkpoint["samples_seen"]),
        )
        self.provider.optimization.load_precision_state_dict(checkpoint["precision_state"])
        self._restore_random_states(checkpoint)
        return dict(checkpoint["data_sampler_state"])

    def _validate(
        self,
        checkpoint: Mapping[str, Any],
        *,
        load_training_state: bool,
    ) -> None:
        required = _TRAINING_REQUIRED_KEYS if load_training_state else _INFERENCE_REQUIRED_KEYS
        missing = sorted(required - set(checkpoint))
        if missing:
            raise ValueError(f"チェックポイントの必須項目がありません: {', '.join(missing)}")
        if checkpoint["format_version"] != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                "チェックポイント形式の版が一致しません: "
                f"checkpoint={checkpoint['format_version']}, "
                f"current={CHECKPOINT_FORMAT_VERSION}"
            )
        expected_method = self.provider.checkpoint_method_name()
        if checkpoint["method_name"] != expected_method:
            raise ValueError(
                "チェックポイントの手法名が一致しません: "
                f"checkpoint={checkpoint['method_name']}, current={expected_method}"
            )
        expected_model_config = self.provider.checkpoint_model_config()
        saved_model_config = checkpoint["model_config"]
        if not isinstance(saved_model_config, Mapping):
            raise ValueError("model_configは辞書である必要があります")
        if _model_config_for_compatibility(saved_model_config) != _model_config_for_compatibility(
            expected_model_config
        ):
            raise ValueError(
                "チェックポイントのモデル構成、クラス数、画像チャンネル数、"
                "またはVAE識別情報が現在の構成と一致しません"
            )
        if checkpoint["model_config_hash"] != _model_config_hash(saved_model_config):
            raise ValueError("チェックポイントのモデル構成ハッシュが一致しません")
        if not isinstance(checkpoint["model_modules"], dict):
            raise ValueError("model_modulesは辞書である必要があります")
        if not isinstance(checkpoint["method_extra_state"], dict):
            raise ValueError("method_extra_stateは辞書である必要があります")
        if load_training_state and not isinstance(checkpoint["data_sampler_state"], dict):
            raise ValueError("data_sampler_stateは辞書である必要があります")

    @staticmethod
    def _restore_random_states(checkpoint: Mapping[str, Any]) -> None:
        saved_cuda_states = checkpoint["torch_cuda_rng_states"]
        current_device_count = torch.cuda.device_count()
        if len(saved_cuda_states) != current_device_count:
            raise ValueError(
                "保存時と再開時のCUDAデバイス数が一致しません: "
                f"checkpoint={len(saved_cuda_states)}, current={current_device_count}"
            )
        random.setstate(_safe_to_python_random_state(checkpoint["python_random_state"]))
        np.random.set_state(_safe_to_numpy_random_state(checkpoint["numpy_random_state"]))
        torch.set_rng_state(checkpoint["torch_cpu_rng_state"])
        if current_device_count > 0:
            torch.cuda.set_rng_state_all(saved_cuda_states)
