from pathlib import Path

from omegaconf import OmegaConf

from usimgen.config.schema import ExperimentConfig


def load_experiment_config(
    config_paths: list[Path], overrides: list[str] | None = None
) -> ExperimentConfig:
    if len(config_paths) == 0:
        raise ValueError("At least one config path is required")

    loaded = [OmegaConf.load(path) for path in config_paths]
    base_cfg = OmegaConf.merge(*loaded)
    cli_cfg = OmegaConf.from_dotlist(overrides or [])
    merged = OmegaConf.merge(base_cfg, cli_cfg)
    cfg_dict = OmegaConf.to_container(merged, resolve=True)
    return ExperimentConfig.model_validate(cfg_dict)
