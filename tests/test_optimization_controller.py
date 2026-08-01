from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from tests.execution_helpers import build_cpu_execution_context
from usimgen.config.schema import TrainConfig
from usimgen.core.execution import ExecutionContext, supports_bf16
from usimgen.core.optimization import TrainOptimizationController


def _build_model_and_optimizer() -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return model, optimizer


def _build_controller(
    optimizer: torch.optim.Optimizer,
    *,
    gradient_accumulation_steps: int,
    max_steps: int,
    learning_rate: float = 1e-3,
    lr_scheduler: str = "constant",
    lr_warmup_steps: int = 0,
    max_grad_norm: float | None = None,
) -> TrainOptimizationController:
    return TrainOptimizationController(
        optimizer=optimizer,
        execution_context=build_cpu_execution_context(),
        train_config=TrainConfig(
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_steps=max_steps,
            learning_rate=learning_rate,
            lr_scheduler=lr_scheduler,
            lr_warmup_steps=lr_warmup_steps,
            max_grad_norm=max_grad_norm,
        ),
    )


def test_optimization_controller_counts_six_micro_steps_as_three_optimizer_steps() -> None:
    model, optimizer = _build_model_and_optimizer()
    controller = _build_controller(
        optimizer,
        gradient_accumulation_steps=2,
        max_steps=3,
    )
    x = torch.randn(2, 4)
    y = torch.randn(2, 2)

    results = []
    for _ in range(6):
        loss = torch.nn.functional.mse_loss(model(x), y)
        results.append(
            controller.backward_step(
                loss,
                metrics={"loss": float(loss.detach())},
                sample_count=2,
            )
        )

    assert [result.did_optimizer_step for result in results] == [
        False,
        True,
        False,
        True,
        False,
        True,
    ]
    assert results[-1].micro_step == 6
    assert results[-1].optimizer_step == 3
    assert results[-1].samples_seen == 12


def test_optimization_controller_does_not_update_incomplete_accumulation() -> None:
    model, optimizer = _build_model_and_optimizer()
    optimizer_step = Mock(wraps=optimizer.step)
    optimizer.step = optimizer_step
    controller = _build_controller(
        optimizer,
        gradient_accumulation_steps=2,
        max_steps=3,
    )

    loss = model(torch.randn(2, 4)).square().mean()
    result = controller.backward_step(loss, metrics={"loss": float(loss.detach())}, sample_count=2)

    assert result.did_optimizer_step is False
    assert result.optimizer_step == 0
    optimizer_step.assert_not_called()


def test_optimization_controller_aggregates_metrics_by_sample_count() -> None:
    model, optimizer = _build_model_and_optimizer()
    controller = _build_controller(
        optimizer,
        gradient_accumulation_steps=2,
        max_steps=1,
    )

    first_loss = model(torch.randn(1, 4)).square().mean()
    first = controller.backward_step(first_loss, metrics={"loss": 2.0}, sample_count=1)
    second_loss = model(torch.randn(3, 4)).square().mean()
    second = controller.backward_step(second_loss, metrics={"loss": 4.0}, sample_count=3)

    assert first.metrics == {}
    assert second.metrics["loss"] == pytest.approx(3.5)
    assert second.samples_seen == 4


def test_accumulated_and_full_batch_updates_match() -> None:
    torch.manual_seed(0)
    full_batch_model = torch.nn.Linear(3, 1)
    accumulated_model = torch.nn.Linear(3, 1)
    accumulated_model.load_state_dict(full_batch_model.state_dict())
    inputs = torch.randn(4, 3)
    targets = torch.randn(4, 1)

    full_optimizer = torch.optim.SGD(full_batch_model.parameters(), lr=0.1)
    accumulated_optimizer = torch.optim.SGD(accumulated_model.parameters(), lr=0.1)
    full_controller = _build_controller(
        full_optimizer,
        gradient_accumulation_steps=1,
        max_steps=1,
    )
    accumulated_controller = _build_controller(
        accumulated_optimizer,
        gradient_accumulation_steps=2,
        max_steps=1,
    )

    full_loss = torch.nn.functional.mse_loss(full_batch_model(inputs), targets)
    full_controller.backward_step(
        full_loss,
        metrics={"loss": float(full_loss.detach())},
        sample_count=4,
    )
    for input_chunk, target_chunk in zip(
        inputs.chunk(2),
        targets.chunk(2),
        strict=True,
    ):
        loss = torch.nn.functional.mse_loss(accumulated_model(input_chunk), target_chunk)
        accumulated_controller.backward_step(
            loss,
            metrics={"loss": float(loss.detach())},
            sample_count=2,
        )

    for full_parameter, accumulated_parameter in zip(
        full_batch_model.parameters(),
        accumulated_model.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(full_parameter, accumulated_parameter)


def test_scheduler_updates_exactly_max_steps() -> None:
    model, optimizer = _build_model_and_optimizer()
    controller = _build_controller(
        optimizer,
        gradient_accumulation_steps=2,
        max_steps=3,
        lr_scheduler="warmup_cosine",
        lr_warmup_steps=1,
    )
    assert controller.scheduler is not None
    scheduler_step = Mock(wraps=controller.scheduler.step)
    controller.scheduler.step = scheduler_step

    for _ in range(6):
        loss = model(torch.randn(2, 4)).square().mean()
        controller.backward_step(
            loss,
            metrics={"loss": float(loss.detach())},
            sample_count=2,
        )

    assert scheduler_step.call_count == 3


def test_gradient_clipping_uses_unique_trainable_optimizer_parameters(monkeypatch) -> None:
    model = torch.nn.Linear(2, 1)
    external_parameter = torch.nn.Parameter(torch.tensor([2.0]))
    frozen_parameter = torch.nn.Parameter(torch.tensor([3.0]), requires_grad=False)
    optimizer = torch.optim.SGD(
        [*model.parameters(), external_parameter, frozen_parameter],
        lr=0.1,
    )
    optimizer.param_groups[0]["params"].append(external_parameter)
    controller = _build_controller(
        optimizer,
        gradient_accumulation_steps=1,
        max_steps=1,
        max_grad_norm=1.0,
    )
    clipped_parameters: list[torch.nn.Parameter] = []

    def _capture_clip(parameters, max_norm):
        del max_norm
        clipped_parameters.extend(parameters)
        return torch.tensor(0.0)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _capture_clip)
    loss = model(torch.ones(1, 2)).sum() + external_parameter.sum()
    controller.backward_step(loss, metrics={"loss": float(loss.detach())}, sample_count=1)

    assert any(parameter is external_parameter for parameter in clipped_parameters)
    assert all(parameter is not frozen_parameter for parameter in clipped_parameters)
    assert len(clipped_parameters) == len({id(parameter) for parameter in clipped_parameters})


def test_optimization_controller_restores_all_training_counters() -> None:
    model, optimizer = _build_model_and_optimizer()
    controller = _build_controller(
        optimizer,
        gradient_accumulation_steps=2,
        max_steps=3,
    )
    for sample_count in (2, 3):
        loss = model(torch.randn(sample_count, 4)).square().mean()
        controller.backward_step(
            loss,
            metrics={"loss": float(loss.detach())},
            sample_count=sample_count,
        )

    restored_model, restored_optimizer = _build_model_and_optimizer()
    restored = _build_controller(
        restored_optimizer,
        gradient_accumulation_steps=2,
        max_steps=3,
    )
    state = controller.state_dict()
    expected_random = torch.rand(4, generator=controller.execution_context.generator)
    restored.load_state_dict(state)
    restored_random = torch.rand(4, generator=restored.execution_context.generator)

    assert restored.get_training_progress() == controller.get_training_progress()
    torch.testing.assert_close(restored_random, expected_random)


def test_constant_scheduler_resume_accepts_new_duration_and_learning_rate() -> None:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.weight], "lr": 0.1, "initial_lr": 0.1},
            {"params": [model.bias], "lr": 0.2, "initial_lr": 0.2},
        ]
    )
    controller = _build_controller(
        optimizer,
        gradient_accumulation_steps=1,
        max_steps=20,
        learning_rate=2e-4,
        lr_scheduler="constant",
        lr_warmup_steps=3,
        max_grad_norm=1.0,
    )
    state = controller.optimization_state_dict()
    state.update(max_steps=10, learning_rate=1e-3)

    controller.load_optimization_state_dict(
        state,
        micro_step=7,
        optimizer_step=7,
        samples_seen=14,
    )

    assert all(group["lr"] == 2e-4 for group in optimizer.param_groups)
    assert all(group["initial_lr"] == 2e-4 for group in optimizer.param_groups)


def test_constant_scheduler_resume_rejects_max_steps_before_optimizer_step() -> None:
    _, optimizer = _build_model_and_optimizer()
    controller = _build_controller(
        optimizer,
        gradient_accumulation_steps=1,
        max_steps=3,
    )
    state = controller.optimization_state_dict()
    state["max_steps"] = 10

    with pytest.raises(ValueError, match="optimizer_step"):
        controller.load_optimization_state_dict(
            state,
            micro_step=4,
            optimizer_step=4,
            samples_seen=8,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_steps", 11),
        ("learning_rate", 2e-3),
        ("lr_warmup_steps", 3),
    ],
)
@pytest.mark.parametrize("lr_scheduler", ["warmup_cosine", "OneCycleLR"])
def test_nonconstant_scheduler_resume_rejects_schedule_setting_changes(
    field: str,
    value: int | float,
    lr_scheduler: str,
) -> None:
    _, optimizer = _build_model_and_optimizer()
    controller = _build_controller(
        optimizer,
        gradient_accumulation_steps=1,
        max_steps=10,
        lr_scheduler=lr_scheduler,
        lr_warmup_steps=2,
    )
    state = controller.optimization_state_dict()
    state[field] = value

    with pytest.raises(ValueError, match="最適化設定"):
        controller.load_optimization_state_dict(
            state,
            micro_step=1,
            optimizer_step=1,
            samples_seen=2,
        )


def test_optimization_controller_rejects_old_state_without_samples_seen() -> None:
    _, optimizer = _build_model_and_optimizer()
    controller = _build_controller(
        optimizer,
        gradient_accumulation_steps=1,
        max_steps=1,
    )

    with pytest.raises(KeyError, match="samples_seen"):
        controller.load_state_dict(
            {
                "micro_step": 1,
                "optimizer_step": 1,
                "scheduler": None,
                "gradient_accumulation_steps": 1,
                "mixed_precision": "no",
                "grad_scaler": {},
            }
        )


def test_optimization_controller_one_cycle_scheduler() -> None:
    model, optimizer = _build_model_and_optimizer()
    controller = _build_controller(
        optimizer,
        gradient_accumulation_steps=1,
        max_steps=6,
        lr_scheduler="OneCycleLR",
        lr_warmup_steps=2,
    )

    lrs = [controller.get_lr()]
    for _ in range(4):
        loss = model(torch.randn(2, 4)).square().mean()
        result = controller.backward_step(
            loss,
            metrics={"loss": float(loss.detach())},
            sample_count=2,
        )
        assert result.did_optimizer_step is True
        lrs.append(controller.get_lr())

    assert isinstance(controller.scheduler, torch.optim.lr_scheduler.OneCycleLR)
    assert max(lrs) > min(lrs)
    assert max(lrs) <= 1e-3
    assert lrs[-1] < max(lrs)


def test_execution_context_disables_autocast_and_scaler_on_cpu_for_no() -> None:
    context = ExecutionContext.create(device="cpu", mixed_precision="no", seed=123)

    with context.autocast():
        assert not torch.is_autocast_enabled("cpu")

    assert context.device == torch.device("cpu")
    assert context.model_compute_dtype == torch.float32
    assert not context.scaler.is_enabled()
    assert context.generator.device.type == "cpu"


def test_execution_context_rejects_fp16_on_cpu() -> None:
    with pytest.raises(ValueError, match="CUDA"):
        ExecutionContext.create(device="cpu", mixed_precision="fp16", seed=123)


@pytest.mark.skipif(
    not supports_bf16("cpu"),
    reason="CPU bf16 autocastに対応していません",
)
def test_execution_context_autocast_scope_contains_model_forward() -> None:
    seen_autocast: list[bool] = []

    class _AutocastProbe(torch.nn.Module):
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            seen_autocast.append(torch.is_autocast_enabled("cpu"))
            return value @ torch.ones((2, 2))

    context = ExecutionContext.create(device="cpu", mixed_precision="bf16", seed=123)
    with context.autocast():
        output = _AutocastProbe()(torch.ones((2, 2)))

    assert seen_autocast == [True]
    assert output.dtype == torch.bfloat16
    assert not context.scaler.is_enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPUがありません")
def test_fp16_unscales_before_clip_and_updates_scaler_after_optimizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = ExecutionContext.create(device="cuda", mixed_precision="fp16", seed=123)
    model = torch.nn.Linear(2, 1).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    controller = TrainOptimizationController(
        optimizer=optimizer,
        train_config=TrainConfig(max_steps=1, max_grad_norm=1.0),
        execution_context=context,
    )
    events: list[str] = []
    original_unscale = context.scaler.unscale_
    original_step = context.scaler.step
    original_update = context.scaler.update
    original_clip = torch.nn.utils.clip_grad_norm_

    def _unscale(optimizer_arg):
        events.append("unscale")
        return original_unscale(optimizer_arg)

    def _clip(parameters, max_norm):
        events.append("clip")
        return original_clip(list(parameters), max_norm)

    def _scaler_step(*args, **kwargs):
        events.append("scaler_step")
        return original_step(*args, **kwargs)

    def _update(*args, **kwargs):
        events.append("scaler_update")
        return original_update(*args, **kwargs)

    monkeypatch.setattr(context.scaler, "unscale_", _unscale)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _clip)
    monkeypatch.setattr(context.scaler, "step", _scaler_step)
    monkeypatch.setattr(context.scaler, "update", _update)

    with context.autocast():
        loss = model(torch.ones((2, 2), device="cuda")).square().mean()
    controller.backward_step(
        loss,
        metrics={"loss": context.metric_value(loss)},
        sample_count=2,
    )

    assert events == ["unscale", "clip", "scaler_step", "scaler_update"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPUがありません")
def test_fp16_nonfinite_gradients_skip_optimizer_update() -> None:
    context = ExecutionContext.create(device="cuda", mixed_precision="fp16", seed=123)
    context.seed_all(123)
    model = torch.nn.Linear(2, 1).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    controller = TrainOptimizationController(
        optimizer=optimizer,
        train_config=TrainConfig(max_steps=1),
        execution_context=context,
    )
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]
    scale_before = context.scaler.get_scale()

    with context.autocast():
        loss = model(torch.ones((2, 2), device="cuda")).sum() * torch.tensor(
            float("inf"),
            device="cuda",
        )
    result = controller.backward_step(
        loss,
        metrics={"loss": context.metric_value(loss)},
        sample_count=2,
    )

    assert not result.did_optimizer_step
    assert result.optimizer_step == 0
    assert context.scaler.get_scale() < scale_before
    for before, after in zip(parameters_before, model.parameters(), strict=True):
        torch.testing.assert_close(before, after)

    with context.autocast():
        finite_loss = model(torch.ones((2, 2), device="cuda")).square().mean()
    finite_result = controller.backward_step(
        finite_loss,
        metrics={"loss": context.metric_value(finite_loss)},
        sample_count=2,
    )

    assert finite_result.did_optimizer_step
    assert torch.isfinite(torch.tensor(finite_result.metrics["loss"]))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
    reason="bf16対応CUDA GPUがありません",
)
def test_bf16_short_training_and_inference() -> None:
    context = ExecutionContext.create(device="cuda", mixed_precision="bf16", seed=123)
    model = torch.nn.Linear(2, 1).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    controller = TrainOptimizationController(
        optimizer=optimizer,
        train_config=TrainConfig(max_steps=1),
        execution_context=context,
    )

    with context.autocast():
        loss = model(torch.ones((2, 2), device="cuda")).square().mean()
    result = controller.backward_step(
        loss,
        metrics={"loss": context.metric_value(loss)},
        sample_count=2,
    )
    with torch.inference_mode(), context.autocast():
        prediction = model(torch.ones((1, 2), device="cuda"))

    assert result.did_optimizer_step
    assert prediction.dtype == torch.bfloat16
    assert not context.scaler.is_enabled()


def test_method_adapters_do_not_select_cuda_individually() -> None:
    methods_dir = Path(__file__).parents[1] / "src" / "usimgen" / "methods"
    adapters = methods_dir.glob("*/adapter.py")

    offenders = [
        path for path in adapters if "torch.cuda.is_available" in path.read_text(encoding="utf-8")
    ]

    assert offenders == []
