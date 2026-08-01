from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from diffusers import UNet2DConditionModel
from pydantic import ValidationError

from tests.execution_helpers import build_cpu_execution_context
from usimgen.config.schema import (
    ControlNetMethodConfig,
    DataConfig,
    ExperimentConfig,
    InferConfig,
    TrainConfig,
)
from usimgen.core.checkpoint import _model_config_hash
from usimgen.core.experiment import build_method_adapter
from usimgen.methods.controlnet import adapter as controlnet_adapter
from usimgen.methods.controlnet import model as controlnet_model
from usimgen.methods.controlnet.model import MaskOnlyControlNet


class _DummyLatentAutoencoder(torch.nn.Module):
    def __init__(
        self,
        pretrained_model_name_or_path: str,
        subfolder: str | None = None,
        freeze: bool = True,
        image_channels: int = 3,
    ) -> None:
        super().__init__()
        del pretrained_model_name_or_path, subfolder, freeze
        self._latent_channels = 4
        self.image_channels = image_channels
        self.scale = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.last_decode_input_dtype: torch.dtype | None = None
        self.last_decode_output_dtype: torch.dtype | None = None
        self.vae = SimpleNamespace(
            config=SimpleNamespace(
                latent_channels=4,
                scaling_factor=1.0,
                block_out_channels=(16, 32, 64, 64),
            )
        )

    def encode(
        self,
        image: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        del generator
        down = F.interpolate(
            image,
            size=(max(image.shape[2] // 8, 1), max(image.shape[3] // 8, 1)),
        )
        if down.shape[1] < self._latent_channels:
            pad = torch.zeros(
                (
                    down.shape[0],
                    self._latent_channels - down.shape[1],
                    down.shape[2],
                    down.shape[3],
                ),
                device=down.device,
                dtype=down.dtype,
            )
            down = torch.cat([down, pad], dim=1)
        return down[:, : self._latent_channels, :, :]

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        self.last_decode_input_dtype = latent.dtype
        up = F.interpolate(
            latent[:, : self.image_channels, :, :],
            scale_factor=8,
            mode="nearest",
        )
        output = up.clamp(-1.0, 1.0)
        self.last_decode_output_dtype = output.dtype
        return output

    @property
    def latent_channels(self) -> int:
        return self._latent_channels

    @property
    def spatial_scale_factor(self) -> int:
        return 8


def _save_tiny_base_unet(
    root: Path,
    *,
    sample_size: int = 8,
    in_channels: int = 4,
    out_channels: int = 4,
    cross_attention_dim: int = 8,
    context_dim: int | None = None,
    seed: int = 0,
) -> tuple[Path, Path, torch.Tensor]:
    torch.manual_seed(seed)
    unet = UNet2DConditionModel(
        sample_size=sample_size,
        in_channels=in_channels,
        out_channels=out_channels,
        layers_per_block=1,
        block_out_channels=(16, 32),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=cross_attention_dim,
        attention_head_dim=4,
        norm_num_groups=4,
    )
    unet_path = root / "base_unet"
    unet.save_pretrained(unet_path, safe_serialization=False)

    actual_context_dim = cross_attention_dim if context_dim is None else context_dim
    fixed_context = torch.linspace(
        -1.0,
        1.0,
        steps=3 * actual_context_dim,
        dtype=torch.float32,
    ).reshape(1, 3, actual_context_dim)
    context_path = root / "fixed_context.pt"
    torch.save({"fixed_context": fixed_context}, context_path)
    return unet_path, context_path, fixed_context


def _model_kwargs(
    unet_path: Path,
    context_path: Path,
    *,
    sample_size: int = 8,
    latent_channels: int = 4,
    cond_channels: int = 4,
    conditioning_scale: float = 0.75,
) -> dict[str, object]:
    return {
        "base_unet_pretrained_model_name_or_path": str(unet_path),
        "base_unet_subfolder": None,
        "base_unet_revision": None,
        "fixed_context_source": "artifact",
        "fixed_context_path": str(context_path),
        "context_pretrained_model_name_or_path": None,
        "tokenizer_subfolder": "tokenizer",
        "text_encoder_subfolder": "text_encoder",
        "context_revision": None,
        "latent_channels": latent_channels,
        "cond_channels": cond_channels,
        "sample_size": sample_size,
        "conditioning_scale": conditioning_scale,
    }


def _build_config(
    tmp_path: Path,
    unet_path: Path,
    context_path: Path,
    *,
    ema_enabled: bool = False,
    conditioning_scale: float = 0.75,
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test_controlnet",
        method=ControlNetMethodConfig(
            base_unet_pretrained_model_name_or_path=str(unet_path),
            base_unet_fixed_context_source="artifact",
            base_unet_fixed_context_path=context_path,
            conditioning_scale=conditioning_scale,
            noise_schedule="linear",
            freeze_vae=True,
            ema_enabled=ema_enabled,
        ),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=tmp_path,
            image_size=64,
            num_classes=4,
            batch_size=1,
            num_workers=0,
        ),
        train=TrainConfig(
            max_steps=1,
            log_every=1,
            save_every=1,
            learning_rate=1e-4,
        ),
        infer=InferConfig(
            checkpoint_path=tmp_path / "unused.pt",
            num_inference_steps=2,
        ),
    )


def _build_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    ema_enabled: bool = False,
    conditioning_scale: float = 0.75,
) -> controlnet_adapter.ControlNetAdapter:
    unet_path, context_path, _ = _save_tiny_base_unet(tmp_path)

    def _build_autoencoder(*, context, source, subfolder, freeze, image_channels):
        return _DummyLatentAutoencoder(
            pretrained_model_name_or_path=source,
            subfolder=subfolder,
            freeze=freeze,
            image_channels=image_channels,
        ).to(context.device)

    monkeypatch.setattr(
        controlnet_adapter,
        "build_latent_autoencoder",
        _build_autoencoder,
    )
    config = _build_config(
        tmp_path,
        unet_path,
        context_path,
        ema_enabled=ema_enabled,
        conditioning_scale=conditioning_scale,
    )
    return build_method_adapter(config, build_cpu_execution_context())


def _make_batch(batch_size: int = 1, image_size: int = 64) -> dict[str, torch.Tensor]:
    semantic_map = _make_spatially_varying_semantic_map(
        batch_size,
        num_classes=4,
        image_size=image_size,
    )
    return {
        "image": torch.randn(batch_size, 3, image_size, image_size),
        "mask_index": semantic_map.argmax(dim=1),
        "semantic_map": semantic_map,
    }


def _make_spatially_varying_semantic_map(
    batch_size: int,
    num_classes: int,
    image_size: int,
) -> torch.Tensor:
    mask_index = torch.zeros(batch_size, image_size, image_size, dtype=torch.long)
    half = image_size // 2
    mask_index[:, :half, half:] = 1
    mask_index[:, half:, :half] = 2
    mask_index[:, half:, half:] = 3
    if batch_size > 1:
        mask_index[1] = torch.rot90(mask_index[1], 1, dims=(0, 1))
    return F.one_hot(mask_index, num_classes=num_classes).permute(0, 3, 1, 2).float()


def test_controlnet_adapter_train_and_infer_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _build_adapter(tmp_path, monkeypatch)
    assert adapter.model.conditioning_scale == 0.75

    batch = _make_batch()
    metrics = adapter.train_step(batch).metrics
    assert "loss" in metrics
    assert isinstance(metrics["loss"], float)

    initial_noise = torch.zeros(1, 4, 8, 8, dtype=torch.float64)
    outputs = adapter.infer(batch, initial_noise=initial_noise)
    assert "generated_image" in outputs
    generated = outputs["generated_image"]
    assert generated.shape == (1, 3, 64, 64)
    assert generated.dtype == torch.float32
    assert adapter.autoencoder.last_decode_input_dtype == torch.float32
    assert adapter.autoencoder.last_decode_output_dtype == torch.float32


@pytest.mark.parametrize("image_size", [64, 128, 256])
def test_controlnet_conditioning_embedding_resizes_once(
    tmp_path: Path,
    image_size: int,
) -> None:
    num_classes = 4
    latent_size = image_size // 8
    unet_path, context_path, _ = _save_tiny_base_unet(
        tmp_path,
        sample_size=latent_size,
    )
    model = MaskOnlyControlNet(
        **_model_kwargs(
            unet_path,
            context_path,
            sample_size=latent_size,
        )
    )
    model.eval()
    latent = torch.randn(1, 4, latent_size, latent_size)
    semantic_map = _make_spatially_varying_semantic_map(1, num_classes, image_size)
    timesteps = torch.tensor([10], dtype=torch.long)
    observed_shapes: dict[str, tuple[int, ...]] = {}

    def _capture_embedding_input(
        _module: torch.nn.Module,
        inputs: tuple[torch.Tensor, ...],
    ) -> None:
        observed_shapes["input"] = tuple(inputs[0].shape)

    def _capture_embedding_output(
        _module: torch.nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        observed_shapes["output"] = tuple(output.shape)

    embedding = model.controlnet.controlnet_cond_embedding
    input_handle = embedding.register_forward_pre_hook(_capture_embedding_input)
    output_handle = embedding.register_forward_hook(_capture_embedding_output)
    try:
        with torch.no_grad():
            noise_pred = model(latent, timesteps, semantic_map)
    finally:
        input_handle.remove()
        output_handle.remove()

    assert noise_pred.shape == latent.shape
    assert observed_shapes["input"] == (1, num_classes, image_size, image_size)
    assert observed_shapes["output"] == (
        1,
        model.controlnet.config.block_out_channels[0],
        latent_size,
        latent_size,
    )
    assert model.controlnet.config.conditioning_channels == num_classes
    assert embedding.conv_in.in_channels == num_classes


def test_controlnet_freezes_base_unet_and_keeps_it_in_eval_mode(tmp_path: Path) -> None:
    unet_path, context_path, _ = _save_tiny_base_unet(tmp_path)
    model = MaskOnlyControlNet(**_model_kwargs(unet_path, context_path))

    assert all(not parameter.requires_grad for parameter in model.base_unet.parameters())
    model.train()
    assert model.training
    assert model.controlnet.training
    assert not model.base_unet.training


def test_controlnet_backward_never_populates_base_unet_gradients(tmp_path: Path) -> None:
    unet_path, context_path, _ = _save_tiny_base_unet(tmp_path)
    model = MaskOnlyControlNet(**_model_kwargs(unet_path, context_path))
    latent = torch.randn(1, 4, 8, 8)
    semantic_map = _make_spatially_varying_semantic_map(1, 4, 64)

    output = model(latent, torch.tensor([10]), semantic_map)
    output.square().mean().backward()

    assert all(parameter.grad is None for parameter in model.base_unet.parameters())
    assert any(parameter.grad is not None for parameter in model.controlnet.parameters())


def test_optimizer_gradient_clipping_and_ema_target_only_controlnet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _build_adapter(tmp_path, monkeypatch, ema_enabled=True)
    optimizer_ids = {
        id(parameter) for group in adapter.optimizer.param_groups for parameter in group["params"]
    }
    controlnet_ids = {
        id(parameter)
        for parameter in adapter.model.controlnet.parameters()
        if parameter.requires_grad
    }
    base_unet_ids = {id(parameter) for parameter in adapter.model.base_unet.parameters()}

    assert optimizer_ids == controlnet_ids
    assert optimizer_ids.isdisjoint(base_unet_ids)
    assert set(adapter.ema._shadow) == {
        key
        for key, value in adapter.model.controlnet.state_dict().items()
        if torch.is_floating_point(value)
    }


def test_controlnet_initial_residuals_are_zero_and_output_matches_base_unet(
    tmp_path: Path,
) -> None:
    unet_path, context_path, _ = _save_tiny_base_unet(tmp_path)
    model = MaskOnlyControlNet(**_model_kwargs(unet_path, context_path))
    model.eval()
    latent = torch.randn(1, 4, 8, 8)
    timesteps = torch.tensor([10])
    semantic_map = _make_spatially_varying_semantic_map(1, 4, 64)
    context = model._context_for(latent)

    with torch.no_grad():
        control_output = model.controlnet(
            sample=latent,
            timestep=timesteps,
            encoder_hidden_states=context,
            controlnet_cond=semantic_map,
            conditioning_scale=model.conditioning_scale,
            return_dict=True,
        )
        wrapped_output = model(latent, timesteps, semantic_map)
        base_output = model.base_unet(
            sample=latent,
            timestep=timesteps,
            encoder_hidden_states=context,
            return_dict=True,
        ).sample

    for residual in control_output.down_block_res_samples:
        assert torch.count_nonzero(residual).item() == 0
    assert torch.count_nonzero(control_output.mid_block_res_sample).item() == 0
    torch.testing.assert_close(wrapped_output, base_output, rtol=1e-5, atol=1e-6)


def test_controlnet_uses_saved_fixed_context_and_conditioning_scale(tmp_path: Path) -> None:
    unet_path, context_path, expected_context = _save_tiny_base_unet(tmp_path)
    conditioning_scale = 0.625
    model = MaskOnlyControlNet(
        **_model_kwargs(
            unet_path,
            context_path,
            conditioning_scale=conditioning_scale,
        )
    )
    latent = torch.randn(2, 4, 8, 8)
    semantic_map = _make_spatially_varying_semantic_map(2, 4, 64)
    timesteps = torch.tensor([10, 20])
    observed: dict[str, object] = {}

    def _capture_controlnet_inputs(
        _module: torch.nn.Module,
        _args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        observed["control_context"] = kwargs["encoder_hidden_states"]
        observed["control_condition"] = kwargs["controlnet_cond"]
        observed["conditioning_scale"] = kwargs["conditioning_scale"]

    def _capture_unet_inputs(
        _module: torch.nn.Module,
        _args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        observed["unet_context"] = kwargs["encoder_hidden_states"]

    control_handle = model.controlnet.register_forward_pre_hook(
        _capture_controlnet_inputs,
        with_kwargs=True,
    )
    unet_handle = model.base_unet.register_forward_pre_hook(
        _capture_unet_inputs,
        with_kwargs=True,
    )
    try:
        with torch.no_grad():
            model(latent, timesteps, semantic_map)
    finally:
        control_handle.remove()
        unet_handle.remove()

    fixed_context = observed["control_context"]
    assert isinstance(fixed_context, torch.Tensor)
    assert fixed_context is observed["unet_context"]
    torch.testing.assert_close(fixed_context[0], expected_context[0])
    torch.testing.assert_close(fixed_context[1], expected_context[0])
    assert observed["control_condition"] is semantic_map
    assert observed["conditioning_scale"] == conditioning_scale
    assert "fixed_context" in dict(model.named_buffers())
    assert torch.count_nonzero(model.fixed_context).item() > 0


def test_stable_diffusion_context_encodes_empty_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers

    observed: dict[str, object] = {}

    class _FakeTokens(dict):
        input_ids = torch.tensor([[1, 2, 3]])
        attention_mask = torch.tensor([[1, 1, 1]])

        def __init__(self) -> None:
            super().__init__(attention_mask=self.attention_mask)

    class _FakeTokenizer:
        model_max_length = 3

        def __call__(self, prompt: str, **kwargs: object) -> _FakeTokens:
            observed["prompt"] = prompt
            observed["tokenizer_call"] = kwargs
            return _FakeTokens()

    class _FakeTextEncoder(torch.nn.Module):
        def forward(self, **kwargs: torch.Tensor) -> SimpleNamespace:
            observed["encoder_call"] = kwargs
            return SimpleNamespace(last_hidden_state=torch.ones(1, 3, 8))

    def _load_tokenizer(source: str, **kwargs: str) -> _FakeTokenizer:
        observed["tokenizer_source"] = source
        observed["tokenizer_load"] = kwargs
        return _FakeTokenizer()

    def _load_text_encoder(source: str, **kwargs: str) -> _FakeTextEncoder:
        observed["text_encoder_source"] = source
        observed["text_encoder_load"] = kwargs
        return _FakeTextEncoder()

    monkeypatch.setattr(
        transformers.CLIPTokenizer,
        "from_pretrained",
        staticmethod(_load_tokenizer),
    )
    monkeypatch.setattr(
        transformers.CLIPTextModel,
        "from_pretrained",
        staticmethod(_load_text_encoder),
    )

    context, metadata = controlnet_model._load_stable_diffusion_context(
        source="stable-diffusion-source",
        tokenizer_subfolder="tokenizer",
        text_encoder_subfolder="text_encoder",
        revision="revision-id",
    )

    torch.testing.assert_close(context, torch.ones(1, 3, 8))
    assert observed["prompt"] == ""
    assert observed["tokenizer_source"] == "stable-diffusion-source"
    assert observed["text_encoder_source"] == "stable-diffusion-source"
    encoder_call = observed["encoder_call"]
    assert isinstance(encoder_call, dict)
    assert set(encoder_call) == {"input_ids", "attention_mask"}
    assert torch.equal(encoder_call["input_ids"], torch.tensor([[1, 2, 3]]))
    assert torch.equal(encoder_call["attention_mask"], torch.tensor([[1, 1, 1]]))
    assert metadata == {
        "method": "stable_diffusion",
        "source": "stable-diffusion-source",
        "tokenizer_subfolder": "tokenizer",
        "text_encoder_subfolder": "text_encoder",
        "revision": "revision-id",
        "prompt": "",
    }


def test_controlnet_infer_does_not_run_zero_mask_unconditional_prediction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _build_adapter(tmp_path, monkeypatch)
    batch = _make_batch()
    observed_conditions: list[torch.Tensor] = []

    def _capture_condition(
        _module: torch.nn.Module,
        args: tuple[torch.Tensor, ...],
    ) -> None:
        observed_conditions.append(args[2].detach().cpu().clone())

    handle = adapter.model.register_forward_pre_hook(_capture_condition)
    try:
        adapter.infer(batch, initial_noise=torch.zeros(1, 4, 8, 8))
    finally:
        handle.remove()

    assert not hasattr(adapter, "guidance_scale")
    assert len(observed_conditions) == adapter.config.infer.num_inference_steps
    for observed in observed_conditions:
        torch.testing.assert_close(observed, batch["semantic_map"])
        assert torch.count_nonzero(observed).item() > 0


def test_controlnet_checkpoint_contains_only_controlnet_and_validates_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _build_adapter(tmp_path / "first", monkeypatch, ema_enabled=True)
    checkpoint_path = tmp_path / "controlnet.pt"
    optimization_state = adapter.optimization.state_dict()
    optimization_state.update(micro_step=1, optimizer_step=1, samples_seen=1)
    adapter.optimization.load_state_dict(optimization_state)
    adapter.save_checkpoint(str(checkpoint_path))

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert set(checkpoint) >= {
        "format_version",
        "model_modules",
        "optimizer",
        "optimization_state",
        "ema",
        "method_extra_state",
    }
    assert "model" not in checkpoint
    assert "autoencoder" not in checkpoint
    assert set(checkpoint["model_modules"]) == {"controlnet"}
    assert all(
        not key.startswith("base_unet.") for key in checkpoint["model_modules"]["controlnet"]
    )
    assert checkpoint["micro_step"] == 1
    assert checkpoint["optimizer_step"] == 1
    assert checkpoint["samples_seen"] == 1
    metadata = checkpoint["method_extra_state"]["controlnet_metadata"]
    assert metadata["base_unet"]["source"] == str((tmp_path / "first" / "base_unet").resolve())
    assert "conditioning_scale" not in metadata["settings"]

    matching_adapter = build_method_adapter(
        adapter.config,
        build_cpu_execution_context(),
    )
    matching_adapter.load_checkpoint(str(checkpoint_path))
    assert matching_adapter.get_training_progress() == adapter.get_training_progress()

    other_unet_path, other_context_path, _ = _save_tiny_base_unet(
        tmp_path / "second",
        seed=1,
    )
    mismatched_config = _build_config(
        tmp_path,
        other_unet_path,
        other_context_path,
        ema_enabled=True,
    )
    mismatched_adapter = build_method_adapter(
        mismatched_config,
        build_cpu_execution_context(),
    )
    with pytest.raises(ValueError, match="識別情報"):
        mismatched_adapter.load_checkpoint(str(checkpoint_path), load_training_state=False)


def test_controlnet_checkpoint_allows_different_conditioning_scale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _build_adapter(
        tmp_path,
        monkeypatch,
        conditioning_scale=0.75,
    )
    checkpoint_path = tmp_path / "controlnet.pt"
    adapter.save_checkpoint(str(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint["model_config"]["method_params"]["conditioning_scale"] = 0.75
    checkpoint["model_config_hash"] = _model_config_hash(checkpoint["model_config"])
    checkpoint["method_extra_state"]["controlnet_metadata"]["settings"]["conditioning_scale"] = 0.75
    torch.save(checkpoint, checkpoint_path)
    changed_config = adapter.config.model_copy(
        update={"method": adapter.config.method.model_copy(update={"conditioning_scale": 1.25})}
    )
    restored = build_method_adapter(
        changed_config,
        build_cpu_execution_context(),
    )

    restored.load_checkpoint(str(checkpoint_path), load_training_state=False)

    assert restored.model.conditioning_scale == 1.25


def test_controlnet_rejects_missing_base_unet_source() -> None:
    with pytest.raises(ValidationError, match="base_unet_pretrained_model_name_or_path"):
        ControlNetMethodConfig(base_unet_fixed_context_source="artifact")


def test_controlnet_rejects_trainable_vae_and_guidance_scale(tmp_path: Path) -> None:
    common_fields = {
        "base_unet_pretrained_model_name_or_path": str(tmp_path / "unet"),
        "base_unet_fixed_context_source": "artifact",
        "base_unet_fixed_context_path": tmp_path / "context.pt",
    }
    with pytest.raises(ValidationError, match="freeze_vae"):
        ControlNetMethodConfig(**common_fields, freeze_vae=False)
    with pytest.raises(ValidationError, match="guidance_scale"):
        ControlNetMethodConfig(**common_fields, guidance_scale=1.5)


@pytest.mark.parametrize(
    ("unet_kwargs", "model_kwargs", "error_match"),
    [
        ({"in_channels": 3}, {}, "入力チャンネル数"),
        ({"out_channels": 3}, {}, "出力チャンネル数"),
        ({"sample_size": 16}, {}, "潜在変数解像度"),
        ({"context_dim": 7}, {}, "固定コンテキスト次元"),
    ],
)
def test_controlnet_rejects_incompatible_base_unet(
    tmp_path: Path,
    unet_kwargs: dict[str, int],
    model_kwargs: dict[str, int],
    error_match: str,
) -> None:
    unet_path, context_path, _ = _save_tiny_base_unet(tmp_path, **unet_kwargs)
    with pytest.raises(ValueError, match=error_match):
        MaskOnlyControlNet(
            **_model_kwargs(
                unet_path,
                context_path,
                **model_kwargs,
            )
        )


def test_controlnet_rejects_mismatched_input_batches_and_channels(tmp_path: Path) -> None:
    unet_path, context_path, _ = _save_tiny_base_unet(tmp_path)
    model = MaskOnlyControlNet(**_model_kwargs(unet_path, context_path))
    latent = torch.randn(2, 4, 8, 8)
    semantic_map = _make_spatially_varying_semantic_map(2, 4, 64)
    timesteps = torch.tensor([10, 20], dtype=torch.long)

    with pytest.raises(ValueError, match="バッチ数"):
        model(latent, timesteps, semantic_map[:1])
    with pytest.raises(ValueError, match="バッチ数"):
        model(latent, timesteps[:1], semantic_map)
    with pytest.raises(ValueError, match="チャンネル数"):
        model(latent, timesteps, semantic_map[:, :3])
