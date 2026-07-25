import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.execution_helpers import build_cpu_execution_context
from usimgen.config.schema import DataConfig, ExperimentConfig, MethodConfig, TrainConfig
from usimgen.core.interfaces import Batch, MethodAdapter, ScalarMetrics, TrainStepResult
from usimgen.data.builder import ResumableBatchSampler
from usimgen.methods.common.checkpoint import (
    _TRAINING_REQUIRED_KEYS,
    CHECKPOINT_FORMAT_VERSION,
)
from usimgen.methods.common.ema import ModuleEMA
from usimgen.methods.common.optimization import TrainOptimizationController


class _ToyAdapter(MethodAdapter):
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.execution_context = build_cpu_execution_context(seed=config.train.seed)
        self.model = torch.nn.Linear(1, 1)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.train.learning_rate,
        )
        self.optimization = TrainOptimizationController(
            optimizer=self.optimizer,
            train_config=config.train,
            execution_context=self.execution_context,
        )
        self.ema = ModuleEMA(decay=0.9, enabled=False)

    def build(self) -> None:
        return

    def train_step(self, batch: Batch) -> TrainStepResult:
        sample_ids = batch["sample_id"]
        assert isinstance(sample_ids, torch.Tensor)
        random_offset = (
            random.random()
            + float(np.random.random())
            + float(torch.rand(()))
            + float(torch.rand((), generator=self.execution_context.generator))
        )
        inputs = sample_ids.float().unsqueeze(1)
        targets = inputs * 0.25 + random_offset
        loss = torch.nn.functional.mse_loss(self.model(inputs), targets)
        return self.optimization.backward_step(
            loss,
            metrics={"loss": float(loss.detach())},
            sample_count=len(sample_ids),
        )

    def validation_step(self, batch: Batch) -> ScalarMetrics:
        del batch
        return {}

    def infer(
        self,
        batch: Batch,
        use_ema: bool | None = None,
        *,
        initial_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del batch, use_ema, initial_noise
        return {}


def _config(
    tmp_path: Path,
    *,
    num_classes: int = 4,
    image_channels: int = 3,
    vae_source: str | None = None,
) -> ExperimentConfig:
    method_params: dict[str, int | str] = {"model_channels": 1}
    if vae_source is not None:
        method_params["vae_pretrained_model_name_or_path"] = vae_source
    return ExperimentConfig(
        experiment_name="checkpoint_test",
        method=MethodConfig(name="sdm", params=method_params),
        data=DataConfig(
            root_dir=tmp_path,
            image_size=8,
            image_channels=image_channels,
            num_classes=num_classes,
            batch_size=2,
            num_workers=0,
        ),
        train=TrainConfig(
            output_dir=tmp_path,
            seed=123,
            max_steps=4,
            gradient_accumulation_steps=2,
            learning_rate=1e-2,
            lr_scheduler="warmup_cosine",
            lr_warmup_steps=1,
            tensorboard_enabled=False,
            preview_enabled=False,
        ),
    )


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _run_steps(
    adapter: _ToyAdapter,
    sampler: ResumableBatchSampler,
    *,
    target_optimizer_step: int,
) -> list[list[int]]:
    observed: list[list[int]] = []
    iterator = iter(sampler)
    while adapter.get_training_progress().optimizer_step < target_optimizer_step:
        try:
            sample_ids = next(iterator)
        except StopIteration:
            iterator = iter(sampler)
            sample_ids = next(iterator)
        observed.append(sample_ids)
        adapter.train_step({"sample_id": torch.tensor(sample_ids)})
        sampler.commit_next_batch()
    return observed


def _assert_nested_equal(left: Any, right: Any) -> None:
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, list | tuple):
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right, strict=True):
            _assert_nested_equal(left_item, right_item)
    else:
        assert left == right


def test_interrupted_resume_matches_continuous_training(tmp_path: Path) -> None:
    config = _config(tmp_path)
    dataset = list(range(10))

    _seed_all(123)
    continuous = _ToyAdapter(config)
    continuous_sampler = ResumableBatchSampler(
        dataset,
        batch_size=2,
        drop_last=True,
        seed=123,
    )
    continuous_ids = _run_steps(
        continuous,
        continuous_sampler,
        target_optimizer_step=4,
    )
    continuous_next_random = (
        random.random(),
        float(np.random.random()),
        float(torch.rand(())),
        float(torch.rand((), generator=continuous.execution_context.generator)),
    )

    _seed_all(123)
    interrupted = _ToyAdapter(config)
    interrupted_sampler = ResumableBatchSampler(
        dataset,
        batch_size=2,
        drop_last=True,
        seed=123,
    )
    _run_steps(interrupted, interrupted_sampler, target_optimizer_step=2)
    checkpoint_path = tmp_path / "resume.pt"
    interrupted.save_checkpoint(
        str(checkpoint_path),
        data_sampler_state=interrupted_sampler.state_dict(),
    )

    _seed_all(999)
    resumed = _ToyAdapter(config)
    resumed_sampler = ResumableBatchSampler(
        dataset,
        batch_size=2,
        drop_last=True,
        seed=999,
    )
    sampler_state = resumed.load_checkpoint(str(checkpoint_path))
    assert sampler_state is not None
    resumed_sampler.load_state_dict(sampler_state)
    resumed_ids = _run_steps(resumed, resumed_sampler, target_optimizer_step=4)
    resumed_next_random = (
        random.random(),
        float(np.random.random()),
        float(torch.rand(())),
        float(torch.rand((), generator=resumed.execution_context.generator)),
    )

    assert resumed_ids[0] == continuous_ids[4]
    _assert_nested_equal(continuous.model.state_dict(), resumed.model.state_dict())
    _assert_nested_equal(
        continuous.optimizer.state_dict(),
        resumed.optimizer.state_dict(),
    )
    assert continuous.optimization.get_lr() == resumed.optimization.get_lr()
    assert continuous.get_training_progress() == resumed.get_training_progress()
    assert continuous_next_random == resumed_next_random


def test_checkpoint_has_safe_versioned_required_format(tmp_path: Path) -> None:
    _seed_all(1)
    adapter = _ToyAdapter(_config(tmp_path))
    sampler = ResumableBatchSampler(
        list(range(4)),
        batch_size=2,
        drop_last=True,
        seed=1,
    )
    checkpoint_path = tmp_path / "safe.pt"
    adapter.save_checkpoint(
        str(checkpoint_path),
        data_sampler_state=sampler.state_dict(),
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert _TRAINING_REQUIRED_KEYS <= set(checkpoint)
    assert checkpoint["experiment_config"]["data"]["root_dir"] == str(tmp_path)
    assert len(checkpoint["model_config_hash"]) == 64


@pytest.mark.parametrize("missing_key", sorted(_TRAINING_REQUIRED_KEYS))
def test_training_load_rejects_each_missing_required_item(
    tmp_path: Path,
    missing_key: str,
) -> None:
    adapter = _ToyAdapter(_config(tmp_path))
    checkpoint_path = tmp_path / "complete.pt"
    adapter.save_checkpoint(str(checkpoint_path), data_sampler_state={"present": True})
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    del checkpoint[missing_key]
    broken_path = tmp_path / f"missing_{missing_key}.pt"
    torch.save(checkpoint, broken_path)

    restored = _ToyAdapter(_config(tmp_path))
    with pytest.raises(ValueError, match=missing_key):
        restored.load_checkpoint(str(broken_path))


def test_inference_load_does_not_require_training_state(tmp_path: Path) -> None:
    adapter = _ToyAdapter(_config(tmp_path))
    checkpoint_path = tmp_path / "full.pt"
    adapter.save_checkpoint(str(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for key in _TRAINING_REQUIRED_KEYS - {
        "format_version",
        "method_name",
        "experiment_config",
        "model_config",
        "model_config_hash",
        "model_modules",
        "ema",
        "method_extra_state",
    }:
        del checkpoint[key]
    inference_path = tmp_path / "inference.pt"
    torch.save(checkpoint, inference_path)

    restored = _ToyAdapter(_config(tmp_path))
    restored.load_checkpoint(str(inference_path), load_training_state=False)
    _assert_nested_equal(adapter.model.state_dict(), restored.model.state_dict())
    assert restored.optimizer.state_dict()["state"] == {}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda payload: payload.__setitem__("format_version", 999), "形式"),
        (lambda payload: payload.__setitem__("method_name", "scdm"), "手法名"),
        (
            lambda payload: payload["model_config"].__setitem__("num_classes", 99),
            "モデル構成",
        ),
    ],
)
def test_checkpoint_rejects_incompatible_identity(
    tmp_path: Path,
    mutate,
    message: str,
) -> None:
    adapter = _ToyAdapter(_config(tmp_path))
    checkpoint_path = tmp_path / "identity.pt"
    adapter.save_checkpoint(str(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    mutate(checkpoint)
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError, match=message):
        _ToyAdapter(_config(tmp_path)).load_checkpoint(str(checkpoint_path))


def test_checkpoint_rejects_changed_class_count(tmp_path: Path) -> None:
    adapter = _ToyAdapter(_config(tmp_path, num_classes=4))
    checkpoint_path = tmp_path / "classes.pt"
    adapter.save_checkpoint(str(checkpoint_path))

    with pytest.raises(ValueError, match="クラス数"):
        _ToyAdapter(_config(tmp_path, num_classes=5)).load_checkpoint(str(checkpoint_path))


@pytest.mark.parametrize(
    "changed_config",
    [
        {"image_channels": 1},
        {"vae_source": "different-vae"},
    ],
)
def test_checkpoint_rejects_changed_image_channels_or_vae(
    tmp_path: Path,
    changed_config: dict[str, Any],
) -> None:
    adapter = _ToyAdapter(_config(tmp_path, vae_source="original-vae"))
    checkpoint_path = tmp_path / "model_identity.pt"
    adapter.save_checkpoint(str(checkpoint_path))

    with pytest.raises(ValueError, match="画像チャンネル数|VAE識別情報"):
        _ToyAdapter(
            _config(
                tmp_path,
                vae_source=changed_config.get("vae_source", "original-vae"),
                image_channels=changed_config.get("image_channels", 3),
            )
        ).load_checkpoint(str(checkpoint_path))


def test_training_load_rejects_changed_cuda_device_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _ToyAdapter(_config(tmp_path))
    checkpoint_path = tmp_path / "cuda_count.pt"
    adapter.save_checkpoint(str(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    saved_count = len(checkpoint["torch_cuda_rng_states"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: saved_count + 1)

    with pytest.raises(ValueError, match="CUDAデバイス数"):
        _ToyAdapter(_config(tmp_path)).load_checkpoint(str(checkpoint_path))


def test_atomic_save_failure_preserves_previous_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _ToyAdapter(_config(tmp_path))
    checkpoint_path = tmp_path / "latest.pt"
    adapter.save_checkpoint(str(checkpoint_path))
    previous = checkpoint_path.read_bytes()

    def _fail_replace(source: Path, destination: Path) -> None:
        del source, destination
        raise OSError("replace failed")

    monkeypatch.setattr("usimgen.methods.common.checkpoint.os.replace", _fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        adapter.save_checkpoint(str(checkpoint_path))

    assert checkpoint_path.read_bytes() == previous
    assert list(tmp_path.glob("*.tmp")) == []


def test_adapters_do_not_contain_checkpoint_serialization() -> None:
    adapters_root = Path("src/usimgen/methods")
    for path in adapters_root.glob("*/adapter.py"):
        source = path.read_text(encoding="utf-8")
        assert "torch.save(" not in source
        assert "torch.load(" not in source
