from pathlib import Path

import torch
from torchvision.transforms import functional as TF

from usimgen.data.adapters import semantic_map_to_rgb
from usimgen.utils.image_channels import convert_tensor_image_channels


def _to_uint8_image(tensor: torch.Tensor) -> torch.Tensor:
    image = ((tensor.detach().cpu().float() + 1.0) / 2.0).clamp(0.0, 1.0)
    return (image * 255.0).round().to(torch.uint8)


def extract_mask_boundaries(mask_index: torch.Tensor) -> torch.Tensor:
    if mask_index.ndim != 3:
        raise ValueError("mask_index must be BxHxW")

    boundaries = torch.zeros_like(mask_index, dtype=torch.bool)
    boundaries[:, 1:, :] |= mask_index[:, 1:, :] != mask_index[:, :-1, :]
    boundaries[:, :-1, :] |= mask_index[:, :-1, :] != mask_index[:, 1:, :]
    boundaries[:, :, 1:] |= mask_index[:, :, 1:] != mask_index[:, :, :-1]
    boundaries[:, :, :-1] |= mask_index[:, :, :-1] != mask_index[:, :, 1:]
    return boundaries


def overlay_boundary_yellow(
    generated_image: torch.Tensor, boundaries: torch.Tensor
) -> torch.Tensor:
    if generated_image.ndim != 4:
        raise ValueError("generated_image must be BxCxHxW")
    if boundaries.ndim != 3:
        raise ValueError("boundaries must be BxHxW")

    overlaid = _to_uint8_image(convert_tensor_image_channels(generated_image, 3))
    if overlaid.shape[0] != boundaries.shape[0] or overlaid.shape[2:] != boundaries.shape[1:]:
        raise ValueError("generated_image and boundaries shape mismatch")

    overlaid[:, 0, :, :][boundaries] = 255
    overlaid[:, 1, :, :][boundaries] = 255
    overlaid[:, 2, :, :][boundaries] = 0
    return overlaid


def compose_preview_panels(
    *,
    semantic_map: torch.Tensor,
    generated_image: torch.Tensor,
    mask_index: torch.Tensor,
    reference_image: torch.Tensor,
) -> list[torch.Tensor]:
    mask_rgb = _to_uint8_image(semantic_map_to_rgb(semantic_map))
    generated = _to_uint8_image(convert_tensor_image_channels(generated_image, 3))
    reference = _to_uint8_image(convert_tensor_image_channels(reference_image, 3))
    boundaries = extract_mask_boundaries(mask_index.detach().cpu())
    generated_with_boundary = overlay_boundary_yellow(generated_image, boundaries)

    panels: list[torch.Tensor] = []
    for idx in range(generated.shape[0]):
        top = torch.cat([mask_rgb[idx], generated[idx]], dim=2)
        bottom = torch.cat([generated_with_boundary[idx], reference[idx]], dim=2)
        panels.append(torch.cat([top, bottom], dim=1))
    return panels


def save_preview_panels(*, panels: list[torch.Tensor], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx, panel in enumerate(panels):
        TF.to_pil_image(panel).save(output_dir / f"sample_{idx:03d}.png")
