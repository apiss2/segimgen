import pytest
import torch

from usimgen.eval import lpips as lpips_module


class _FakeLpipsModel:
    def __init__(self) -> None:
        self.real_batch: torch.Tensor | None = None
        self.generated_batch: torch.Tensor | None = None
        self.normalize: bool | None = None

    def __call__(
        self,
        real_batch: torch.Tensor,
        generated_batch: torch.Tensor,
        *,
        normalize: bool,
    ) -> torch.Tensor:
        self.real_batch = real_batch
        self.generated_batch = generated_batch
        self.normalize = normalize
        return torch.tensor([[[[0.1]]], [[[0.3]]]])


class _FakeCachedLpipsModel:
    def __init__(self) -> None:
        self.device: torch.device | None = None
        self.training = True

    def to(self, device: torch.device) -> "_FakeCachedLpipsModel":
        self.device = device
        return self

    def eval(self) -> "_FakeCachedLpipsModel":
        self.training = False
        return self


def test_get_lpips_model_builds_and_caches_learned_alexnet(monkeypatch) -> None:
    constructor_kwargs: list[dict[str, object]] = []

    def _build_model(**kwargs) -> _FakeCachedLpipsModel:
        constructor_kwargs.append(kwargs)
        return _FakeCachedLpipsModel()

    monkeypatch.setattr(lpips_module, "_LPIPS_MODEL", None)
    monkeypatch.setattr(lpips_module, "_LPIPS_MODEL_DEVICE", None)
    monkeypatch.setattr(lpips_module.lpips, "LPIPS", _build_model)
    device = torch.device("cpu")

    first_model = lpips_module._get_lpips_model(device)
    second_model = lpips_module._get_lpips_model(device)

    assert first_model is second_model
    assert constructor_kwargs == [
        {
            "net": "alex",
            "lpips": True,
            "pretrained": True,
            "pnet_rand": False,
            "eval_mode": True,
            "verbose": False,
        }
    ]
    assert first_model.device == device
    assert first_model.training is False


def test_compute_lpips_uses_learned_model_with_normalized_rgb_inputs(monkeypatch) -> None:
    model = _FakeLpipsModel()
    monkeypatch.setattr(lpips_module, "_get_lpips_model", lambda device: model)
    real_images = torch.full((2, 1, 8, 8), 0.25)
    generated_images = torch.full((2, 1, 8, 8), 0.75)

    score = lpips_module.compute_lpips(real_images, generated_images)

    assert score == pytest.approx(0.2)
    assert model.real_batch is not None
    assert model.generated_batch is not None
    assert model.real_batch.shape == (2, 3, 8, 8)
    assert model.generated_batch.shape == (2, 3, 8, 8)
    assert torch.all(model.real_batch == 0.25)
    assert torch.all(model.generated_batch == 0.75)
    assert model.normalize is True


@pytest.mark.parametrize(
    ("real_shape", "generated_shape", "message"),
    [
        ((3, 8, 8), (3, 8, 8), "must be BCHW tensors"),
        ((2, 3, 8, 8), (1, 3, 8, 8), "must have the same shape"),
        ((0, 3, 8, 8), (0, 3, 8, 8), "must not be empty"),
    ],
)
def test_compute_lpips_rejects_invalid_inputs(
    real_shape: tuple[int, ...],
    generated_shape: tuple[int, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        lpips_module.compute_lpips(torch.zeros(real_shape), torch.zeros(generated_shape))
