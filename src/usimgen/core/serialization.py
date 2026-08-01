from os import PathLike
from typing import Any, BinaryIO

import torch

TorchArtifactSource = str | PathLike[str] | BinaryIO


def load_model_artifact(
    source: TorchArtifactSource,
    *,
    map_location: Any = "cpu",
    weights_only: bool = True,
) -> object:
    """モデル付属成果物を安全な既定値で読み込む。"""
    return torch.load(
        source,
        map_location=map_location,
        weights_only=weights_only,
    )
