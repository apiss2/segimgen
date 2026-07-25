import torch

from usimgen.utils.visualization import compose_preview_panels, extract_mask_boundaries


def test_extract_mask_boundaries_detects_class_edges() -> None:
    mask_index = torch.tensor([[[0, 0, 1], [0, 1, 1], [0, 1, 1]]], dtype=torch.int64)
    boundaries = extract_mask_boundaries(mask_index)
    assert boundaries.shape == mask_index.shape
    assert boundaries.any()


def test_compose_preview_panels_outputs_2x2_grid_with_yellow_boundary() -> None:
    semantic_map = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    semantic_map[:, 0, :, :] = 1.0

    generated_image = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    reference_image = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    mask_index = torch.zeros((1, 4, 4), dtype=torch.int64)
    mask_index[:, :, 2:] = 1

    panels = compose_preview_panels(
        semantic_map=semantic_map,
        generated_image=generated_image,
        mask_index=mask_index,
        reference_image=reference_image,
    )

    assert len(panels) == 1
    panel = panels[0]
    assert panel.dtype == torch.uint8
    assert panel.shape == (3, 8, 8)

    # Bottom-left tile is generated image with boundary overwrite.
    bottom_left = panel[:, 4:, :4]
    yellow_pixel = (bottom_left[0] == 255) & (bottom_left[1] == 255) & (bottom_left[2] == 0)
    assert yellow_pixel.any()


def test_compose_preview_panels_accepts_grayscale_images() -> None:
    semantic_map = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    semantic_map[:, 0, :, :] = 1.0

    generated_image = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    reference_image = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    mask_index = torch.zeros((1, 4, 4), dtype=torch.int64)
    mask_index[:, :, 2:] = 1

    panels = compose_preview_panels(
        semantic_map=semantic_map,
        generated_image=generated_image,
        mask_index=mask_index,
        reference_image=reference_image,
    )

    assert len(panels) == 1
    assert panels[0].shape == (3, 8, 8)
