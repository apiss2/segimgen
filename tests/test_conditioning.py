import pytest
import torch

from usimgen.methods.common.conditioning import (
    drop_condition,
    extract_mask_edges,
    semantic_map_to_mask_image,
    semantic_map_to_palette_image,
)


def test_semantic_map_to_mask_image_maps_class_range_and_channels() -> None:
    semantic_map = torch.zeros(1, 3, 1, 3)
    semantic_map[0, 0, 0, 0] = 1.0
    semantic_map[0, 1, 0, 1] = 1.0
    semantic_map[0, 2, 0, 2] = 1.0

    mask_image = semantic_map_to_mask_image(semantic_map, image_channels=3)

    assert mask_image.shape == (1, 3, 1, 3)
    assert torch.equal(mask_image[0, 0], torch.tensor([[-1.0, 0.0, 1.0]]))
    assert torch.equal(mask_image[:, 0], mask_image[:, 1])
    assert torch.equal(mask_image[:, 1], mask_image[:, 2])


def test_semantic_map_to_mask_image_preserves_single_channel_values() -> None:
    semantic_map = torch.tensor([[[[0.0, 0.5, 1.0]]]])

    mask_image = semantic_map_to_mask_image(semantic_map, image_channels=1)

    assert torch.equal(mask_image, torch.tensor([[[[-1.0, 0.0, 1.0]]]]))


def test_semantic_map_to_palette_image_matches_semflow_palette() -> None:
    semantic_map = torch.zeros(1, 3, 1, 3)
    semantic_map[0, 0, 0, 0] = 1.0
    semantic_map[0, 1, 0, 1] = 1.0
    semantic_map[0, 2, 0, 2] = 1.0

    palette_image = semantic_map_to_palette_image(semantic_map)

    expected = torch.tensor(
        [
            [
                [[-1.0, -1.0, -1.0]],
                [[-1.0, -1.0, -1.0]],
                [[-1.0, -1.0 + 100.0 / 255.0, -1.0 + 200.0 / 255.0]],
            ]
        ]
    )
    torch.testing.assert_close(palette_image, expected)


def test_extract_mask_edges_marks_both_sides_of_boundaries() -> None:
    mask_index = torch.tensor([[[0, 0, 1], [0, 2, 1]]])

    edges = extract_mask_edges(mask_index)

    assert edges.shape == (1, 1, 2, 3)
    assert edges.dtype == torch.float32
    assert torch.equal(
        edges,
        torch.tensor([[[[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]]]]),
    )


def test_extract_mask_edges_rejects_non_batched_index_map() -> None:
    with pytest.raises(ValueError, match="BxHxW"):
        extract_mask_edges(torch.zeros(2, 2))


def test_drop_condition_is_reproducible_and_drops_whole_samples() -> None:
    condition = torch.ones(8, 3, 2, 2)
    first_generator = torch.Generator().manual_seed(42)
    second_generator = torch.Generator().manual_seed(42)

    first = drop_condition(condition, drop_rate=0.5, generator=first_generator)
    second = drop_condition(condition, drop_rate=0.5, generator=second_generator)

    assert torch.equal(first, second)
    flattened = first.flatten(start_dim=1)
    assert torch.all((flattened == 0.0).all(dim=1) | (flattened == 1.0).all(dim=1))
    assert (flattened == 0.0).all(dim=1).any()
    assert (flattened == 1.0).all(dim=1).any()


def test_drop_condition_handles_boundary_rates() -> None:
    condition = torch.ones(2, 1, 1, 1)
    generator = torch.Generator().manual_seed(0)

    assert drop_condition(condition, drop_rate=0.0, generator=generator) is condition
    assert (
        torch.count_nonzero(drop_condition(condition, drop_rate=1.0, generator=generator)).item()
        == 0
    )
