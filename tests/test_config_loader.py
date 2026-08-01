from pathlib import Path
from textwrap import dedent, indent

import pytest
from pydantic import ValidationError

from usimgen.config.loader import load_experiment_config

_METHODS = {
    "sdm": "name: sdm",
    "scdm": "name: scdm",
    "controlnet": """
        name: controlnet
        base_unet_pretrained_model_name_or_path: base-unet
        base_unet_fixed_context_source: stable_diffusion
    """,
    "scp_diff": """
        name: scp_diff
        base_unet_pretrained_model_name_or_path: base-unet
        base_unet_fixed_context_source: stable_diffusion
    """,
    "semflow": "name: semflow",
    "symmflow": "name: symmflow",
    "symmflow_lite": "name: symmflow_lite",
}


def _write_config(
    tmp_path: Path,
    method_yaml: str,
    *,
    data_yaml: str = "",
    train_yaml: str = "",
    infer_yaml: str | None = None,
    filename: str = "config.yaml",
    image_size: int = 64,
) -> Path:
    infer_section = ""
    if infer_yaml is not None:
        infer_section = f"\ninfer:\n{indent(dedent(infer_yaml).strip(), '  ')}\n"
    content = f"""
experiment_name: config_test
method:
{indent(dedent(method_yaml).strip(), "  ")}
data:
  root_dir: ./dataset
  image_size: {image_size}
{indent(dedent(data_yaml).strip(), "  ") if data_yaml.strip() else ""}
train:
{indent(dedent(train_yaml).strip(), "  ") if train_yaml.strip() else "  output_dir: ./output"}
{infer_section}
"""
    path = tmp_path / filename
    path.write_text(dedent(content), encoding="utf-8")
    return path


@pytest.mark.parametrize("method_name", tuple(_METHODS))
def test_loads_minimum_valid_config_for_each_method(
    tmp_path: Path,
    method_name: str,
) -> None:
    infer_yaml = "checkpoint_path: ./checkpoint.pt" if method_name == "scp_diff" else None
    path = _write_config(tmp_path, _METHODS[method_name], infer_yaml=infer_yaml)

    config = load_experiment_config([path])

    assert config.method.name == method_name


@pytest.mark.parametrize("method_name", tuple(_METHODS))
def test_rejects_unknown_method_field_for_each_method(
    tmp_path: Path,
    method_name: str,
) -> None:
    method_yaml = f"{dedent(_METHODS[method_name]).strip()}\nunknown_setting: true"
    infer_yaml = "checkpoint_path: ./checkpoint.pt" if method_name == "scp_diff" else None
    path = _write_config(tmp_path, method_yaml, infer_yaml=infer_yaml)

    with pytest.raises(ValidationError, match="unknown_setting"):
        load_experiment_config([path])


@pytest.mark.parametrize(
    ("method_yaml", "data_yaml", "train_yaml", "error"),
    [
        ("name: sdm\nmodel_channels: wide", "", "", "model_channels"),
        ("name: sdm\ndrop_rate: 1.1", "", "", "drop_rate"),
        (
            "name: sdm\nchannels: [32, 64]\nchannel_mult: [1, 2]",
            "",
            "",
            "channels",
        ),
        ("name: sdm", "", "learning_rate: -0.001", "learning_rate"),
        ("name: sdm", "", "max_steps: 0", "max_steps"),
        ("name: sdm\nema_decay: 0.0", "", "", "ema_decay"),
        (
            "name: sdm",
            "augment_hflip_prob: 1.1",
            "",
            "augment_hflip_prob",
        ),
        (
            "name: sdm\nchannel_mult: [1, 2]\nattention_resolutions: [12]",
            "",
            "",
            "attention_resolutions",
        ),
        (
            "name: sdm\nchannel_mult: [1, 2]\nattention_resolutions: [64]\n"
            "model_channels: 30\nnum_heads: 4",
            "",
            "",
            "num_heads",
        ),
    ],
)
def test_rejects_invalid_type_range_and_spade_relationships(
    tmp_path: Path,
    method_yaml: str,
    data_yaml: str,
    train_yaml: str,
    error: str,
) -> None:
    path = _write_config(
        tmp_path,
        method_yaml,
        data_yaml=data_yaml,
        train_yaml=train_yaml,
    )

    with pytest.raises(ValidationError, match=error):
        load_experiment_config([path])


@pytest.mark.parametrize(
    ("method_yaml", "error"),
    [
        ("name: scdm\ncond_opt: unsupported", "cond_opt"),
        ("name: scdm\ndataset_mode: unsupported", "dataset_mode"),
        (
            "name: scdm\ncond_diffuse: false\ncond_opt: discrete_zero_uniform",
            "cond_diffuse",
        ),
        (
            "name: scdm\ncond_opt: discrete_zero_uniform\npsiphi_path: ./psiphi.npy",
            "discrete_zero_uniform",
        ),
    ],
)
def test_rejects_invalid_scdm_condition_diffusion(
    tmp_path: Path,
    method_yaml: str,
    error: str,
) -> None:
    path = _write_config(tmp_path, method_yaml)

    with pytest.raises(ValidationError, match=error):
        load_experiment_config([path])


@pytest.mark.parametrize("method_name", ["sdm", "scdm"])
@pytest.mark.parametrize(
    ("guidance_scale", "drop_rate"),
    [
        (0.5, 0.1),
        (1.0, 0.0),
        (1.5, 0.9),
    ],
)
def test_accepts_valid_classifier_free_guidance_settings(
    tmp_path: Path,
    method_name: str,
    guidance_scale: float,
    drop_rate: float,
) -> None:
    path = _write_config(
        tmp_path,
        f"name: {method_name}\nguidance_scale: {guidance_scale}\ndrop_rate: {drop_rate}",
    )

    config = load_experiment_config([path])

    assert config.method.guidance_scale == guidance_scale
    assert config.method.drop_rate == drop_rate


@pytest.mark.parametrize("method_name", ["sdm", "scdm"])
@pytest.mark.parametrize("guidance_scale", [0.5, 1.5])
@pytest.mark.parametrize("drop_rate", [0.0, 1.0])
def test_rejects_classifier_free_guidance_without_mixed_condition_training(
    tmp_path: Path,
    method_name: str,
    guidance_scale: float,
    drop_rate: float,
) -> None:
    path = _write_config(
        tmp_path,
        f"name: {method_name}\nguidance_scale: {guidance_scale}\ndrop_rate: {drop_rate}",
    )

    with pytest.raises(ValidationError, match="drop_rate"):
        load_experiment_config([path])


@pytest.mark.parametrize(
    ("method_yaml", "error"),
    [
        (
            "name: controlnet\nbase_unet_fixed_context_source: stable_diffusion",
            "base_unet_pretrained_model_name_or_path",
        ),
        (
            "name: controlnet\nbase_unet_pretrained_model_name_or_path: base-unet",
            "base_unet_fixed_context_source",
        ),
        (
            "name: controlnet\nbase_unet_pretrained_model_name_or_path: base-unet\n"
            "base_unet_fixed_context_source: stable_diffusion\nconditioning_scale: -0.1",
            "conditioning_scale",
        ),
        (
            "name: controlnet\nbase_unet_pretrained_model_name_or_path: base-unet\n"
            "base_unet_fixed_context_source: stable_diffusion\nfreeze_vae: false",
            "freeze_vae",
        ),
        (
            "name: controlnet\nbase_unet_pretrained_model_name_or_path: base-unet\n"
            "base_unet_fixed_context_source: artifact",
            "base_unet_fixed_context_path",
        ),
    ],
)
def test_rejects_invalid_controlnet_settings(
    tmp_path: Path,
    method_yaml: str,
    error: str,
) -> None:
    path = _write_config(tmp_path, method_yaml)

    with pytest.raises(ValidationError, match=error):
        load_experiment_config([path])


@pytest.mark.parametrize(
    ("addition", "infer_yaml", "error"),
    [
        ("prior_type: unknown", "checkpoint_path: ./checkpoint.pt", "prior_type"),
        ("prior_type: spatial", "checkpoint_path: ./checkpoint.pt", "prior_stats_path"),
        (
            "num_train_timesteps: 10\nprior_diffusion_step: 10",
            "checkpoint_path: ./checkpoint.pt",
            "prior_diffusion_step",
        ),
        ("", None, "infer"),
    ],
)
def test_rejects_invalid_scp_diff_settings(
    tmp_path: Path,
    addition: str,
    infer_yaml: str | None,
    error: str,
) -> None:
    method_yaml = dedent(_METHODS["scp_diff"]).strip()
    if addition:
        method_yaml = f"{method_yaml}\n{addition}"
    path = _write_config(tmp_path, method_yaml, infer_yaml=infer_yaml)

    with pytest.raises(ValidationError, match=error):
        load_experiment_config([path])


@pytest.mark.parametrize(
    ("method_yaml", "error"),
    [
        ("name: semflow\nmodel_channels: 0", "model_channels"),
        ("name: symmflow\nbeta: 0.0", "beta"),
        ("name: symmflow\nimage_weight: 1.1", "image_weight"),
        ("name: symmflow\nsigma_min: 0.0", "sigma_min"),
        ("name: symmflow_lite\nsigma_min: 1.1", "sigma_min"),
    ],
)
def test_rejects_invalid_flow_settings(
    tmp_path: Path,
    method_yaml: str,
    error: str,
) -> None:
    path = _write_config(tmp_path, method_yaml)

    with pytest.raises(ValidationError, match=error):
        load_experiment_config([path])


@pytest.mark.parametrize("image_size", [4, 65])
def test_rejects_invalid_vae_latent_resolution(
    tmp_path: Path,
    image_size: int,
) -> None:
    path = _write_config(
        tmp_path,
        "name: semflow",
        image_size=image_size,
    )

    with pytest.raises(ValidationError, match="image_size|潜在解像度"):
        load_experiment_config([path])


@pytest.mark.parametrize(
    ("method_name", "sampler"),
    [
        ("sdm", "euler"),
        ("scdm", "heun"),
        ("controlnet", "euler"),
        ("scp_diff", "heun"),
        ("semflow", "ddpm"),
        ("symmflow", "ddim"),
        ("symmflow_lite", "dpmpp_2m"),
    ],
)
def test_rejects_sampler_not_supported_by_method(
    tmp_path: Path,
    method_name: str,
    sampler: str,
) -> None:
    infer_yaml = f"checkpoint_path: ./checkpoint.pt\nsampler: {sampler}"
    path = _write_config(tmp_path, _METHODS[method_name], infer_yaml=infer_yaml)

    with pytest.raises(ValidationError, match="sampler"):
        load_experiment_config([path])


@pytest.mark.parametrize(
    "infer_yaml",
    [
        "checkpoint_path: ./checkpoint.pt\nsampler: ddpm\neta: 0.1",
        "checkpoint_path: ./checkpoint.pt\nsampler: ddim\nsolver_order: 3",
    ],
)
def test_rejects_sampler_specific_options(
    tmp_path: Path,
    infer_yaml: str,
) -> None:
    path = _write_config(tmp_path, "name: sdm", infer_yaml=infer_yaml)

    with pytest.raises(ValidationError):
        load_experiment_config([path])


def test_cli_override_is_validated_after_merge(tmp_path: Path) -> None:
    path = _write_config(tmp_path, "name: sdm")

    with pytest.raises(ValidationError, match="drop_rate"):
        load_experiment_config([path], overrides=["method.drop_rate=1.5"])


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (["infer.sampler=euler"], "sampler"),
        (["infer.sampler=ddpm", "infer.eta=0.1"], "eta"),
        (["infer.sampler=ddim", "infer.solver_order=3"], "solver_order"),
    ],
)
def test_cli_override_revalidates_sampler_constraints(
    tmp_path: Path,
    overrides: list[str],
    error: str,
) -> None:
    path = _write_config(
        tmp_path,
        "name: sdm",
        infer_yaml="checkpoint_path: ./checkpoint.pt",
    )

    with pytest.raises(ValidationError, match=error):
        load_experiment_config([path], overrides=overrides)


@pytest.mark.parametrize("method_name", tuple(_METHODS))
def test_omitted_method_defaults_are_deterministic(
    tmp_path: Path,
    method_name: str,
) -> None:
    expected_default = {
        "sdm": ("model_channels", 64),
        "scdm": ("cond_opt", "discrete_zero_classwise"),
        "controlnet": ("conditioning_scale", 1.0),
        "scp_diff": ("prior_type", "normal"),
        "semflow": ("model_channels", 64),
        "symmflow": ("beta", 15.0),
        "symmflow_lite": ("beta", 15.0),
    }
    infer_yaml = "checkpoint_path: ./checkpoint.pt" if method_name == "scp_diff" else None
    first_path = _write_config(
        tmp_path,
        _METHODS[method_name],
        infer_yaml=infer_yaml,
        filename="first.yaml",
    )
    second_path = _write_config(
        tmp_path,
        _METHODS[method_name],
        infer_yaml=infer_yaml,
        filename="second.yaml",
    )

    first = load_experiment_config([first_path])
    second = load_experiment_config([second_path])

    assert first.method.model_dump() == second.method.model_dump()
    field_name, value = expected_default[method_name]
    assert getattr(first.method, field_name) == value
