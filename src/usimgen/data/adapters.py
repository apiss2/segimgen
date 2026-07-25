import torch


def mask_to_onehot(
    mask_index: torch.Tensor, num_classes: int, ignore_index: int | None = None
) -> torch.Tensor:
    if mask_index.ndim != 2:
        raise ValueError("mask_index must be HxW tensor")

    if ignore_index is None:
        if mask_index.min() < 0 or mask_index.max() >= num_classes:
            raise ValueError("mask_index contains values outside [0, num_classes-1]")
        onehot = torch.nn.functional.one_hot(mask_index.long(), num_classes=num_classes)
        return onehot.permute(2, 0, 1).float()

    valid_mask = mask_index != ignore_index
    if valid_mask.any():
        min_value = mask_index[valid_mask].min()
        max_value = mask_index[valid_mask].max()
        if min_value < 0 or max_value >= num_classes:
            raise ValueError(
                "mask_index contains values outside [0, num_classes-1] excluding ignore"
            )

    safe_mask = mask_index.clone()
    safe_mask[~valid_mask] = 0
    onehot = torch.nn.functional.one_hot(safe_mask.long(), num_classes=num_classes)
    onehot = onehot.permute(2, 0, 1).float()
    return onehot * valid_mask.unsqueeze(0).float()


def semantic_map_to_rgb(semantic_map: torch.Tensor) -> torch.Tensor:
    if semantic_map.ndim != 4:
        raise ValueError("semantic_map must be BxCxHxW tensor")

    class_index = semantic_map.argmax(dim=1)
    red = ((class_index * 37) % 256).float()
    green = ((class_index * 67) % 256).float()
    blue = ((class_index * 97) % 256).float()

    rgb = torch.stack([red, green, blue], dim=1) / 127.5 - 1.0
    return rgb
