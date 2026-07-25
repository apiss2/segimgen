from importlib.resources import files
from pathlib import Path

import numpy as np
import torch

from tests.execution_helpers import build_cpu_execution_context
from usimgen.config.schema import DataConfig, ExperimentConfig, MethodConfig, TrainConfig
from usimgen.core.experiment import build_method_adapter


def _build_config(
    tmp_path: Path,
    psiphi_path: Path | None,
    dataset_mode: str = "ade20k",
) -> ExperimentConfig:
    params: dict[str, object] = {
        "model_channels": 16,
        "channels": "16,32,32",
        "num_res_blocks": 2,
        "mid_attention": True,
        "drop_rate": 0.2,
        "guidance_scale": 1.5,
        "noise_schedule": "linear",
        "cond_diffuse": True,
        "cond_opt": "discrete_zero_classwise",
        "dataset_mode": dataset_mode,
        "no_instance": False,
    }
    if psiphi_path is not None:
        params["psiphi_path"] = str(psiphi_path)

    return ExperimentConfig(
        experiment_name="test_scdm",
        method=MethodConfig(
            name="scdm",
            params=params,
        ),
        data=DataConfig(
            dataset="standard_pairs",
            root_dir=tmp_path,
            image_size=16,
            num_classes=4,
            batch_size=1,
            num_workers=0,
        ),
        train=TrainConfig(max_steps=1, log_every=1, save_every=1, learning_rate=1e-4),
    )


def test_scdm_adapter_uses_packaged_default_psiphi(tmp_path: Path) -> None:
    config = _build_config(tmp_path, psiphi_path=None, dataset_mode="celeba")
    adapter = build_method_adapter(config, build_cpu_execution_context())

    with files("usimgen.assets").joinpath("scdm", "celeba_psiphi.npy").open("rb") as handle:
        expected = np.load(handle)[: config.data.num_classes].astype(np.float32)

    assert adapter.psiphi is not None
    assert torch.allclose(adapter.psiphi.cpu(), torch.from_numpy(expected))


def test_scdm_adapter_train_and_infer_contract(tmp_path: Path) -> None:
    psiphi_path = tmp_path / "psiphi.npy"
    np.save(psiphi_path, np.array([0.95, 0.9, 0.85, 0.8], dtype=np.float32))

    config = _build_config(tmp_path, psiphi_path)
    adapter = build_method_adapter(config, build_cpu_execution_context())

    batch = {
        "image": torch.randn(1, 3, 16, 16),
        "mask_index": torch.zeros(1, 16, 16, dtype=torch.int64),
        "semantic_map": torch.zeros(1, 4, 16, 16),
    }
    batch["semantic_map"][:, 1, :, :] = 1.0

    metrics = adapter.train_step(batch).metrics
    assert "loss" in metrics
    assert isinstance(metrics["loss"], float)

    initial_noise = torch.zeros(1, 3, 16, 16)
    outputs = adapter.infer(batch, initial_noise=initial_noise)
    assert "generated_image" in outputs
    generated = outputs["generated_image"]
    assert generated.shape == (1, 3, 16, 16)
    assert generated.dtype == torch.float32


def test_scdm_condition_map_uses_instance_edge_and_keeps_edge_undiffused(tmp_path: Path) -> None:
    psiphi_path = tmp_path / "psiphi.npy"
    np.save(psiphi_path, np.array([0.95, 0.9, 0.85, 0.8], dtype=np.float32))

    config = _build_config(tmp_path, psiphi_path)
    adapter = build_method_adapter(config, build_cpu_execution_context())

    mask = torch.zeros(1, 16, 16, dtype=torch.int64)
    mask[:, :, 8:] = 1
    semantic = torch.nn.functional.one_hot(mask, num_classes=4).permute(0, 3, 1, 2).float()
    batch = {
        "image": torch.randn(1, 3, 16, 16),
        "mask_index": mask,
        "semantic_map": semantic,
    }

    cond_map = adapter._build_condition_map(batch)
    assert cond_map.shape == (1, 5, 16, 16)
    assert torch.any(cond_map[:, -1:, :, :] > 0.0)

    t = torch.full(
        (1,),
        adapter.noise_scheduler.config.num_train_timesteps - 1,
        dtype=torch.long,
        device=cond_map.device,
    )
    diffused = adapter._diffuse_condition_map(cond_map, t)
    assert torch.equal(diffused[:, -1:, :, :], cond_map[:, -1:, :, :])


def test_scdm_condition_map_respects_semantic_map_input(tmp_path: Path) -> None:
    psiphi_path = tmp_path / "psiphi.npy"
    np.save(psiphi_path, np.array([0.95, 0.9, 0.85, 0.8], dtype=np.float32))

    config = _build_config(tmp_path, psiphi_path)
    adapter = build_method_adapter(config, build_cpu_execution_context())

    mask = torch.zeros(1, 16, 16, dtype=torch.int64)
    mask[:, 8:, :] = 2
    semantic = torch.zeros(1, 4, 16, 16)
    semantic[:, 3, :, :] = 1.0

    cond_map = adapter._build_condition_map(
        {
            "image": torch.randn(1, 3, 16, 16),
            "mask_index": mask,
            "semantic_map": semantic,
        }
    )
    assert torch.equal(cond_map[:, :4, :, :], semantic.to(cond_map.device))
    assert torch.any(cond_map[:, -1:, :, :] > 0.0)

    assert adapter.psiphi is not None
    assert adapter.psiphi.shape[0] == 4
