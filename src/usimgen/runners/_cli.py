import argparse
from pathlib import Path

from usimgen.config.loader import load_experiment_config
from usimgen.config.schema import ExperimentConfig


def build_common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", nargs="+", required=True, type=Path)
    parser.add_argument("--set", nargs="*", default=[])
    return parser


def load_config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    return load_experiment_config(config_paths=args.config, overrides=args.set)
