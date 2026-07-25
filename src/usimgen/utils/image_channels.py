import torch


def validate_image_channels(image_channels: int) -> int:
    value = int(image_channels)
    if value not in (1, 3):
        raise ValueError("image_channels must be 1 or 3")
    return value


def resolve_pil_mode(image_channels: int) -> str:
    resolved = validate_image_channels(image_channels)
    return "L" if resolved == 1 else "RGB"


def convert_tensor_image_channels(images: torch.Tensor, target_channels: int) -> torch.Tensor:
    resolved_target = validate_image_channels(target_channels)
    if images.ndim == 3:
        channel_dim = 0
    elif images.ndim == 4:
        channel_dim = 1
    else:
        raise ValueError("images must be CHW or BCHW tensor")

    current_channels = int(images.shape[channel_dim])
    validate_image_channels(current_channels)
    if current_channels == resolved_target:
        return images

    if current_channels == 1 and resolved_target == 3:
        repeat_dims = [1] * images.ndim
        repeat_dims[channel_dim] = 3
        return images.repeat(*repeat_dims)

    weights = torch.tensor([0.299, 0.587, 0.114], device=images.device, dtype=images.dtype)
    if images.ndim == 3:
        gray = (images * weights.view(3, 1, 1)).sum(dim=0, keepdim=True)
        return gray

    gray = (images * weights.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
    return gray
