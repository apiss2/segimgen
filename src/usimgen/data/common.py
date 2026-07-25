from dataclasses import dataclass

import torch


@dataclass
class Batch:
    image: torch.Tensor
    mask_index: torch.Tensor
    semantic_map: torch.Tensor
