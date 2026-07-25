import torch

from usimgen.config.schema import TrainConfig
from usimgen.methods.common.optimization import TrainOptimizationController


def _build_model_and_optimizer() -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return model, optimizer


def test_optimization_controller_gradient_accumulation() -> None:
    model, optimizer = _build_model_and_optimizer()
    controller = TrainOptimizationController(
        model=model,
        optimizer=optimizer,
        train_config=TrainConfig(
            gradient_accumulation_steps=2,
            max_steps=4,
            lr_scheduler="constant",
        ),
    )

    x = torch.randn(2, 4)
    y = torch.randn(2, 2)

    output1 = model(x)
    loss1 = torch.nn.functional.mse_loss(output1, y)
    did_step_1 = controller.backward_step(loss1)
    assert did_step_1 is False

    output2 = model(x)
    loss2 = torch.nn.functional.mse_loss(output2, y)
    did_step_2 = controller.backward_step(loss2)
    assert did_step_2 is True


def test_optimization_controller_warmup_cosine_scheduler() -> None:
    model, optimizer = _build_model_and_optimizer()
    controller = TrainOptimizationController(
        model=model,
        optimizer=optimizer,
        train_config=TrainConfig(
            gradient_accumulation_steps=1,
            max_steps=6,
            lr_scheduler="warmup_cosine",
            lr_warmup_steps=2,
        ),
    )

    x = torch.randn(2, 4)
    y = torch.randn(2, 2)

    lrs: list[float] = []
    for _ in range(4):
        output = model(x)
        loss = torch.nn.functional.mse_loss(output, y)
        did_step = controller.backward_step(loss)
        assert did_step is True
        lrs.append(controller.get_lr())

    assert lrs[0] == lrs[1]
    assert lrs[2] < lrs[1]
    assert lrs[3] <= lrs[2]


def test_optimization_controller_one_cycle_scheduler() -> None:
    model, optimizer = _build_model_and_optimizer()
    controller = TrainOptimizationController(
        model=model,
        optimizer=optimizer,
        train_config=TrainConfig(
            gradient_accumulation_steps=1,
            max_steps=6,
            learning_rate=1e-3,
            lr_scheduler="OneCycleLR",
            lr_warmup_steps=2,
        ),
    )

    x = torch.randn(2, 4)
    y = torch.randn(2, 2)

    lrs = [controller.get_lr()]
    for _ in range(4):
        output = model(x)
        loss = torch.nn.functional.mse_loss(output, y)
        did_step = controller.backward_step(loss)
        assert did_step is True
        lrs.append(controller.get_lr())

    assert isinstance(controller.scheduler, torch.optim.lr_scheduler.OneCycleLR)
    assert max(lrs) > min(lrs)
    assert max(lrs) <= 1e-3
    assert lrs[-1] < max(lrs)
