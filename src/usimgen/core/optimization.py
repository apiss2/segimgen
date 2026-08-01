"""学習時の最適化更新と進捗状態を管理する。"""

import math
from typing import Any

import torch

from usimgen.config.schema import TrainConfig
from usimgen.core.execution import ExecutionContext
from usimgen.core.interfaces import ScalarMetrics, TrainingProgress, TrainStepResult


class TrainOptimizationController:
    def __init__(
        self,
        *,
        optimizer: torch.optim.Optimizer,
        train_config: TrainConfig,
        execution_context: ExecutionContext,
    ) -> None:
        self.optimizer = optimizer
        self.execution_context = execution_context
        self.gradient_accumulation_steps = max(1, int(train_config.gradient_accumulation_steps))
        self.max_grad_norm = train_config.max_grad_norm
        self.lr_scheduler_type = train_config.lr_scheduler
        self.lr_warmup_steps = max(0, int(train_config.lr_warmup_steps))
        self.max_steps = max(1, int(train_config.max_steps))
        self.learning_rate = float(train_config.learning_rate)
        self._micro_step = 0
        self._optimizer_step = 0
        self._samples_seen = 0
        self._metric_weighted_sums: dict[str, float] = {}
        self._metric_sample_count = 0
        total_optimizer_steps = self.max_steps

        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        if self.lr_scheduler_type == "warmup_cosine":
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=self._build_warmup_cosine_lambda(total_optimizer_steps),
            )
        elif self.lr_scheduler_type == "OneCycleLR":
            warmup_steps = min(self.lr_warmup_steps, total_optimizer_steps)
            pct_start = float(warmup_steps) / float(total_optimizer_steps)
            pct_start = min(max(pct_start, 0.0), 1.0)
            div_factor = max(self.learning_rate / 1e-6, 1.0)
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.learning_rate,
                total_steps=total_optimizer_steps,
                pct_start=pct_start,
                anneal_strategy="cos",
                cycle_momentum=False,
                div_factor=div_factor,
                final_div_factor=1.0,
            )

        self.optimizer.zero_grad(set_to_none=True)

    def _build_warmup_cosine_lambda(self, total_optimizer_steps: int):
        warmup_steps = min(self.lr_warmup_steps, total_optimizer_steps)

        def _lr_lambda(current_step: int) -> float:
            if warmup_steps > 0 and current_step < warmup_steps:
                return float(current_step + 1) / float(warmup_steps)

            if total_optimizer_steps <= warmup_steps:
                return 1.0

            progress = float(current_step - warmup_steps) / float(
                total_optimizer_steps - warmup_steps
            )
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return _lr_lambda

    def backward_step(
        self,
        loss: torch.Tensor,
        *,
        metrics: ScalarMetrics,
        sample_count: int,
    ) -> TrainStepResult:
        if self._optimizer_step >= self.max_steps:
            raise RuntimeError("optimizer_stepがtrain.max_stepsへ到達した後は学習できません")
        if sample_count <= 0:
            raise ValueError("sample_countは1以上である必要があります")

        accumulated_loss = loss / float(self.gradient_accumulation_steps)
        self.execution_context.scaler.scale(accumulated_loss).backward()

        self._micro_step += 1
        self._samples_seen += sample_count
        self._metric_sample_count += sample_count
        for name, value in metrics.items():
            self._metric_weighted_sums[name] = (
                self._metric_weighted_sums.get(name, 0.0) + float(value) * sample_count
            )

        should_step = self._micro_step % self.gradient_accumulation_steps == 0
        if not should_step:
            return TrainStepResult(
                metrics={},
                did_optimizer_step=False,
                micro_step=self._micro_step,
                optimizer_step=self._optimizer_step,
                samples_seen=self._samples_seen,
            )

        scaler = self.execution_context.scaler
        if scaler.is_enabled():
            scaler.unscale_(self.optimizer)

        if self.max_grad_norm is not None and self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self._trainable_optimizer_parameters(),
                self.max_grad_norm,
            )

        optimizer_updated = True
        if scaler.is_enabled():
            scale_before_step = scaler.get_scale()
            scaler.step(self.optimizer)
            scaler.update()
            optimizer_updated = scaler.get_scale() >= scale_before_step
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if optimizer_updated and self.scheduler is not None:
            self.scheduler.step()

        if not optimizer_updated:
            self._metric_weighted_sums.clear()
            self._metric_sample_count = 0
            return TrainStepResult(
                metrics={},
                did_optimizer_step=False,
                micro_step=self._micro_step,
                optimizer_step=self._optimizer_step,
                samples_seen=self._samples_seen,
            )

        self._optimizer_step += 1
        averaged_metrics = {
            name: weighted_sum / float(self._metric_sample_count)
            for name, weighted_sum in self._metric_weighted_sums.items()
        }
        averaged_metrics["lr"] = self.get_lr()
        self._metric_weighted_sums.clear()
        self._metric_sample_count = 0
        return TrainStepResult(
            metrics=averaged_metrics,
            did_optimizer_step=True,
            micro_step=self._micro_step,
            optimizer_step=self._optimizer_step,
            samples_seen=self._samples_seen,
        )

    def _trainable_optimizer_parameters(self) -> list[torch.nn.Parameter]:
        parameters: list[torch.nn.Parameter] = []
        seen_parameter_ids: set[int] = set()
        for param_group in self.optimizer.param_groups:
            for parameter in param_group["params"]:
                parameter_id = id(parameter)
                if parameter.requires_grad and parameter_id not in seen_parameter_ids:
                    parameters.append(parameter)
                    seen_parameter_ids.add(parameter_id)
        return parameters

    def get_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def get_training_progress(self) -> TrainingProgress:
        return TrainingProgress(
            micro_step=self._micro_step,
            optimizer_step=self._optimizer_step,
            samples_seen=self._samples_seen,
        )

    def is_accumulation_complete(self) -> bool:
        return (
            self._micro_step % self.gradient_accumulation_steps == 0
            and self._metric_sample_count == 0
            and len(self._metric_weighted_sums) == 0
        )

    def optimization_state_dict(self) -> dict[str, Any]:
        return {
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "lr_scheduler_type": self.lr_scheduler_type,
            "lr_warmup_steps": self.lr_warmup_steps,
            "max_steps": self.max_steps,
            "learning_rate": self.learning_rate,
            "max_grad_norm": self.max_grad_norm,
        }

    def precision_state_dict(self) -> dict[str, Any]:
        return {
            "mixed_precision": self.execution_context.mixed_precision,
            "grad_scaler": self.execution_context.scaler.state_dict(),
            "execution_generator_state": self.execution_context.generator.get_state(),
        }

    def load_optimization_state_dict(
        self,
        state: dict[str, Any],
        *,
        micro_step: int,
        optimizer_step: int,
        samples_seen: int,
    ) -> None:
        required = {
            "scheduler",
            "gradient_accumulation_steps",
            "lr_scheduler_type",
            "lr_warmup_steps",
            "max_steps",
            "learning_rate",
            "max_grad_norm",
        }
        missing = required - set(state)
        if missing:
            raise ValueError(
                "optimization_stateの必須項目がありません: " + ", ".join(sorted(missing))
            )
        saved_accumulation_steps = int(state["gradient_accumulation_steps"])
        if saved_accumulation_steps != self.gradient_accumulation_steps:
            raise ValueError(
                "チェックポイントと現在のgradient_accumulation_stepsが一致しません: "
                f"checkpoint={saved_accumulation_steps}, "
                f"current={self.gradient_accumulation_steps}"
            )
        if state["lr_scheduler_type"] != self.lr_scheduler_type:
            raise ValueError(
                "チェックポイントと現在のlr_schedulerが一致しません: "
                f"checkpoint={state['lr_scheduler_type']}, current={self.lr_scheduler_type}"
            )
        saved_common_settings = (
            int(state["lr_warmup_steps"]),
            state["max_grad_norm"],
        )
        current_common_settings = (
            self.lr_warmup_steps,
            self.max_grad_norm,
        )
        if saved_common_settings != current_common_settings:
            raise ValueError("チェックポイントと現在の最適化設定が一致しません")
        if self.lr_scheduler_type != "constant":
            saved_scheduler_settings = (
                int(state["max_steps"]),
                float(state["learning_rate"]),
            )
            current_scheduler_settings = (
                self.max_steps,
                self.learning_rate,
            )
            if saved_scheduler_settings != current_scheduler_settings:
                raise ValueError("チェックポイントと現在の最適化設定が一致しません")
        if optimizer_step > self.max_steps:
            raise ValueError(
                "現在のtrain.max_stepsはチェックポイントのoptimizer_step以上で"
                "ある必要があります: "
                f"optimizer_step={optimizer_step}, max_steps={self.max_steps}"
            )
        if micro_step % self.gradient_accumulation_steps != 0:
            raise ValueError("未完了の勾配累積を含むチェックポイントは再開できません")
        self._micro_step = int(micro_step)
        self._optimizer_step = int(optimizer_step)
        self._samples_seen = int(samples_seen)
        self._metric_weighted_sums.clear()
        self._metric_sample_count = 0
        scheduler_state = state["scheduler"]
        if self.scheduler is None:
            if scheduler_state is not None:
                raise ValueError("現在無効なSchedulerの状態が保存されています")
        else:
            if scheduler_state is None:
                raise ValueError("Scheduler state is required when scheduler is enabled")
            self.scheduler.load_state_dict(scheduler_state)
        if self.lr_scheduler_type == "constant":
            for parameter_group in self.optimizer.param_groups:
                parameter_group["lr"] = self.learning_rate
                if "initial_lr" in parameter_group:
                    parameter_group["initial_lr"] = self.learning_rate

    def load_precision_state_dict(self, state: dict[str, Any]) -> None:
        required = {"mixed_precision", "grad_scaler", "execution_generator_state"}
        missing = required - set(state)
        if missing:
            raise ValueError("precision_stateの必須項目がありません: " + ", ".join(sorted(missing)))
        saved_mixed_precision = state["mixed_precision"]
        if saved_mixed_precision != self.execution_context.mixed_precision:
            raise ValueError(
                "チェックポイントと現在のmixed_precisionが一致しません: "
                f"checkpoint={saved_mixed_precision}, "
                f"current={self.execution_context.mixed_precision}"
            )
        self.execution_context.scaler.load_state_dict(state["grad_scaler"])
        self.execution_context.generator.set_state(state["execution_generator_state"])

    def state_dict(self) -> dict[str, Any]:
        return {
            "micro_step": self._micro_step,
            "optimizer_step": self._optimizer_step,
            "samples_seen": self._samples_seen,
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "mixed_precision": self.execution_context.mixed_precision,
            "grad_scaler": self.execution_context.scaler.state_dict(),
            "generator_state": self.execution_context.generator.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.load_optimization_state_dict(
            {
                "scheduler": state["scheduler"],
                "gradient_accumulation_steps": state["gradient_accumulation_steps"],
                "lr_scheduler_type": self.lr_scheduler_type,
                "lr_warmup_steps": self.lr_warmup_steps,
                "max_steps": self.max_steps,
                "learning_rate": self.learning_rate,
                "max_grad_norm": self.max_grad_norm,
            },
            micro_step=int(state["micro_step"]),
            optimizer_step=int(state["optimizer_step"]),
            samples_seen=int(state["samples_seen"]),
        )
        self.load_precision_state_dict(
            {
                "mixed_precision": state["mixed_precision"],
                "grad_scaler": state["grad_scaler"],
                "execution_generator_state": state["generator_state"],
            }
        )
