"""手法に依存しない学習更新、検証、EMA、保存処理を提供する。"""

from collections.abc import Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import torch

from usimgen.config.schema import ExperimentConfig
from usimgen.core.checkpoint import CheckpointManager, build_model_config
from usimgen.core.ema import ModuleEMA
from usimgen.core.execution import ExecutionContext
from usimgen.core.interfaces import (
    Batch,
    LossOutput,
    Method,
    ScalarMetrics,
    TrainingProgress,
    TrainStepResult,
    resolve_batch_size,
)
from usimgen.core.optimization import TrainOptimizationController


class TrainingEngine:
    """手法固有の損失を共通の学習更新へ接続する。"""

    def __init__(
        self,
        *,
        method: Method,
        config: ExperimentConfig,
        execution_context: ExecutionContext,
        ema_module: torch.nn.Module,
        ema_enabled: bool,
        ema_decay: float,
        ema_use_for_infer: bool,
        module_training_modes: Mapping[torch.nn.Module, bool],
    ) -> None:
        self.method = method
        self.config = config
        self.execution_context = execution_context
        self.ema_module = ema_module
        self.ema_use_for_infer = bool(ema_use_for_infer)
        self.module_training_modes = dict(module_training_modes)

        parameters = list(method.trainable_parameters())
        if not parameters:
            raise ValueError("学習可能なパラメーターがありません")
        optimizer_kwargs: dict[str, object] = {"lr": config.train.learning_rate}
        if config.train.optimizer_foreach is not None:
            optimizer_kwargs["foreach"] = config.train.optimizer_foreach
        if config.train.optimizer == "adamw":
            self.optimizer = torch.optim.AdamW(parameters, **optimizer_kwargs)
        elif config.train.optimizer == "adafactor":
            optimizer_kwargs["weight_decay"] = 0.01
            self.optimizer = torch.optim.Adafactor(parameters, **optimizer_kwargs)
        else:
            raise ValueError(f"未対応のオプティマイザーです: {config.train.optimizer}")
        self.optimization = TrainOptimizationController(
            optimizer=self.optimizer,
            train_config=config.train,
            execution_context=execution_context,
        )
        self.ema = ModuleEMA(decay=ema_decay, enabled=ema_enabled)
        self.ema.initialize(ema_module)

    def _move_batch_to_device(self, batch: Batch) -> Batch:
        return {
            name: value.to(self.execution_context.device)
            if isinstance(value, torch.Tensor)
            else value
            for name, value in batch.items()
        }

    def _set_training_modes(self) -> None:
        for module, training in self.module_training_modes.items():
            module.train(training)

    def _set_validation_modes(self) -> None:
        for module in self.module_training_modes:
            module.eval()

    def _resolve_metrics(self, output: LossOutput) -> ScalarMetrics:
        values = dict(output.metrics)
        values.setdefault("loss", output.loss)
        return {
            name: (
                self.execution_context.metric_value(value)
                if isinstance(value, torch.Tensor)
                else float(value)
            )
            for name, value in values.items()
        }

    def train_step(self, batch: Batch) -> TrainStepResult:
        """損失計算からオプティマイザー更新とEMA更新までを実行する。"""
        self._set_training_modes()
        device_batch = self._move_batch_to_device(batch)
        with self.execution_context.autocast():
            output = self.method.compute_loss(device_batch)
        result = self.optimization.backward_step(
            output.loss,
            metrics=self._resolve_metrics(output),
            sample_count=resolve_batch_size(device_batch),
        )
        if result.did_optimizer_step:
            self.ema.update(self.ema_module)
        return result

    @torch.inference_mode()
    def validation_step(self, batch: Batch) -> ScalarMetrics:
        """パラメーターを更新せずに手法固有の損失を評価する。"""
        self._set_validation_modes()
        device_batch = self._move_batch_to_device(batch)
        with self.execution_context.autocast():
            output = self.method.compute_loss(device_batch)
        return self._resolve_metrics(output)

    def ema_scope(self, use_ema: bool | None = None) -> AbstractContextManager[None]:
        """指定期間だけ推論対象モジュールへEMA重みを適用する。"""
        apply_ema = self.ema_use_for_infer if use_ema is None else use_ema
        return self.ema.average_parameters(
            self.ema_module,
            enabled=apply_ema,
        )

    def save_checkpoint(
        self,
        checkpoint_path: str | Path,
        *,
        data_sampler_state: Mapping[str, Any] | None = None,
    ) -> None:
        CheckpointManager(self).save(
            checkpoint_path,
            data_sampler_state=data_sampler_state,
        )

    def load_checkpoint(
        self,
        checkpoint_path: str | Path,
        *,
        load_training_state: bool = True,
    ) -> dict[str, Any] | None:
        return CheckpointManager(self).load(
            checkpoint_path,
            load_training_state=load_training_state,
        )

    def checkpoint_method_name(self) -> str:
        return self.config.method.name

    def checkpoint_model_config(self) -> dict[str, Any]:
        return build_model_config(
            self.config,
            method_name=self.checkpoint_method_name(),
        )

    def checkpoint_model_modules(self) -> Mapping[str, torch.nn.Module]:
        return self.method.checkpoint_modules()

    def checkpoint_method_extra_state(self) -> dict[str, object]:
        return self.method.extra_state_dict()

    def load_checkpoint_method_extra_state(
        self,
        state: Mapping[str, object],
        *,
        load_training_state: bool,
    ) -> None:
        del load_training_state
        self.method.load_extra_state_dict(state)

    def get_training_progress(self) -> TrainingProgress:
        return self.optimization.get_training_progress()
