from collections.abc import Mapping, MutableMapping
from typing import Any

from torch import nn


def load_autoencoder_state_if_present(
    *,
    checkpoint: Mapping[str, Any],
    autoencoder: nn.Module,
    freeze_vae: bool,
) -> None:
    autoencoder_state = checkpoint.get("autoencoder")
    if autoencoder_state is None:
        if freeze_vae:
            return
        raise ValueError(
            "Checkpoint does not contain 'autoencoder'"
            " but current config requires trainable autoencoder"
        )

    autoencoder.load_state_dict(autoencoder_state)


def save_autoencoder_state_if_trainable(
    *,
    checkpoint: MutableMapping[str, Any],
    autoencoder: nn.Module,
    freeze_vae: bool,
) -> None:
    if freeze_vae:
        return

    checkpoint["autoencoder"] = autoencoder.state_dict()
