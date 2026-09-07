import sys
from types import SimpleNamespace

import torch
from torch import nn

from usimgen.methods.semflow import model as semflow_model


class _DummyUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            in_channels=4,
            out_channels=4,
            cross_attention_dim=768,
            down_block_types=("CrossAttnDownBlock2D",),
            up_block_types=("CrossAttnUpBlock2D",),
            mid_block_type="UNetMidBlock2DCrossAttn",
        )
        self.seen_context: torch.Tensor | None = None

    def forward(
        self,
        *,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        return_dict: bool,
    ) -> SimpleNamespace:
        del timestep, return_dict
        self.seen_context = encoder_hidden_states
        return SimpleNamespace(sample=sample)


def test_semflow_unet_forwards_fixed_null_context(monkeypatch) -> None:
    dummy_unet = _DummyUNet()
    null_context = torch.ones(1, 77, 768)
    monkeypatch.setattr(
        semflow_model.UNet2DConditionModel,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: dummy_unet),
    )
    monkeypatch.setattr(semflow_model, "_load_null_context", lambda **kwargs: null_context)

    model = semflow_model.SemFlowUNet(
        pretrained_model_name_or_path="test-model",
        latent_channels=4,
    )
    state = torch.randn(2, 4, 8, 8)
    output = model(state, torch.tensor([0.0, 1000.0]))

    torch.testing.assert_close(output, state)
    assert dummy_unet.seen_context is not None
    assert dummy_unet.seen_context.shape == (2, 77, 768)
    torch.testing.assert_close(dummy_unet.seen_context, null_context.expand(2, -1, -1))


def test_load_null_context_uses_input_ids_only(monkeypatch) -> None:
    class DummyTokenizer:
        model_max_length = 77

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            del args, kwargs
            return cls()

        def __call__(self, *args, **kwargs):
            del args, kwargs
            return SimpleNamespace(
                input_ids=torch.zeros(1, self.model_max_length, dtype=torch.long),
                attention_mask=torch.ones(1, self.model_max_length, dtype=torch.long),
            )

    class DummyTextEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_kwargs: dict[str, torch.Tensor] | None = None

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            del args, kwargs
            return cls()

        def forward(self, **kwargs):
            self.seen_kwargs = kwargs
            return SimpleNamespace(last_hidden_state=torch.zeros(1, 77, 768))

    text_encoder = DummyTextEncoder()
    monkeypatch.setattr(
        DummyTextEncoder,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: text_encoder),
    )
    fake_transformers = SimpleNamespace(
        CLIPTextModel=DummyTextEncoder,
        CLIPTokenizer=DummyTokenizer,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    context = semflow_model._load_null_context(
        source="test-model",
        tokenizer_subfolder="tokenizer",
        text_encoder_subfolder="text_encoder",
        revision=None,
    )

    assert context.shape == (1, 77, 768)
    assert text_encoder.seen_kwargs is not None
    assert set(text_encoder.seen_kwargs) == {"input_ids"}
