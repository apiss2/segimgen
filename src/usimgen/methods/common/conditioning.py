"""複数手法で共有する条件画像の変換処理。"""

import torch

from usimgen.utils.image_channels import convert_tensor_image_channels


def semantic_map_to_mask_image(
    semantic_map: torch.Tensor,
    *,
    image_channels: int,
) -> torch.Tensor:
    """one-hot意味マップをVAEへ入力できる[-1, 1]のマスク画像へ変換する。"""
    if semantic_map.shape[1] <= 1:
        normalized = semantic_map[:, :1, :, :]
    else:
        class_index = torch.argmax(semantic_map, dim=1, keepdim=True).float()
        normalized = class_index / float(semantic_map.shape[1] - 1)
    return convert_tensor_image_channels(normalized * 2.0 - 1.0, image_channels)


def semantic_map_to_palette_image(
    semantic_map: torch.Tensor,
    *,
    palette_size: int = 6,
    palette_step: int = 50,
) -> torch.Tensor:
    """one-hot意味マップをSemFlowのRGB palette画像へ変換する。"""
    if semantic_map.ndim != 4:
        raise ValueError("semantic_mapはBCHWテンソルである必要があります")
    if palette_size < 1 or palette_step < 1:
        raise ValueError("palette_sizeとpalette_stepは1以上である必要があります")
    if palette_step * (palette_size - 1) >= 256:
        raise ValueError("palette_step * (palette_size - 1)は256未満である必要があります")

    class_count = int(semantic_map.shape[1])
    if class_count > palette_size**3:
        raise ValueError("クラス数がsemantic paletteの表現可能数を超えています")

    class_index = semantic_map.argmax(dim=1)
    red = class_index // (palette_size * palette_size)
    green = (class_index // palette_size) % palette_size
    blue = class_index % palette_size
    palette = torch.stack((red, green, blue), dim=1).to(dtype=semantic_map.dtype)
    return palette * (2.0 * float(palette_step) / 255.0) - 1.0


def extract_mask_edges(mask_index: torch.Tensor) -> torch.Tensor:
    """BxHxWのクラスIDマスクから4近傍の境界をBx1xHxWで返す。"""
    if mask_index.ndim != 3:
        raise ValueError("mask_indexはBxHxWテンソルである必要があります")

    edge = torch.zeros_like(mask_index, dtype=torch.bool)
    horizontal = mask_index[:, :, 1:] != mask_index[:, :, :-1]
    vertical = mask_index[:, 1:, :] != mask_index[:, :-1, :]
    edge[:, :, 1:] |= horizontal
    edge[:, :, :-1] |= horizontal
    edge[:, 1:, :] |= vertical
    edge[:, :-1, :] |= vertical
    return edge.float().unsqueeze(1)


def drop_condition(
    condition: torch.Tensor,
    *,
    drop_rate: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """標本単位のclassifier-free guidance用条件脱落を適用する。"""
    if drop_rate <= 0.0:
        return condition
    keep_mask = (
        torch.rand(
            (condition.shape[0], 1, 1, 1),
            device=condition.device,
            generator=generator,
        )
        > drop_rate
    ).to(dtype=condition.dtype)
    return condition * keep_mask
