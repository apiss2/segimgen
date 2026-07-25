import math
from typing import Any

import torch

from usimgen.config.schema import TrainConfig


class TrainOptimizationController:
    def __init__(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_config: TrainConfig,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.gradient_accumulation_steps = max(1, int(train_config.gradient_accumulation_steps))
        self.max_grad_norm = train_config.max_grad_norm
        self.lr_scheduler_type = train_config.lr_scheduler
        self.lr_warmup_steps = max(0, int(train_config.lr_warmup_steps))
        self.max_steps = max(1, int(train_config.max_steps))
        self.learning_rate = float(train_config.learning_rate)
        self._micro_step = 0
        self._optimizer_step = 0
        total_optimizer_steps = max(
            math.ceil(self.max_steps / self.gradient_accumulation_steps),
            1,
        )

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

    def backward_step(self, loss: torch.Tensor, *, force_step: bool = False) -> bool:
        scaled_loss = loss / float(self.gradient_accumulation_steps)
        scaled_loss.backward()

        self._micro_step += 1
        should_step = (self._micro_step % self.gradient_accumulation_steps == 0) or force_step
        if not should_step:
            return False

        if self.max_grad_norm is not None and self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.scheduler is not None:
            self.scheduler.step()

        self._optimizer_step += 1
        return True

    def get_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def state_dict(self) -> dict[str, Any]:
        return {
            "micro_step": self._micro_step,
            "optimizer_step": self._optimizer_step,
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._micro_step = int(state["micro_step"])
        self._optimizer_step = int(state["optimizer_step"])
        if self.scheduler is not None:
            scheduler_state = state["scheduler"]
            if scheduler_state is None:
                raise ValueError("Scheduler state is required when scheduler is enabled")
            self.scheduler.load_state_dict(scheduler_state)
