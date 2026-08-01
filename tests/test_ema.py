import pytest
import torch

from usimgen.core.ema import ModuleEMA


def test_average_parameters_restores_model_when_body_raises() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.0)
    ema = ModuleEMA(decay=0.5, enabled=True)
    ema.initialize(model)

    model.weight.data.fill_(3.0)
    trained_weight = model.weight.detach().clone()

    with pytest.raises(RuntimeError, match="推論失敗"):
        with ema.average_parameters(model):
            torch.testing.assert_close(model.weight, torch.ones_like(model.weight))
            raise RuntimeError("推論失敗")

    torch.testing.assert_close(model.weight, trained_weight)


def test_average_parameters_can_be_disabled_without_initialized_shadow() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(2.0)
    ema = ModuleEMA(decay=0.5, enabled=True)

    with ema.average_parameters(model, enabled=False):
        model.weight.data.add_(1.0)

    torch.testing.assert_close(model.weight, torch.full_like(model.weight, 3.0))
