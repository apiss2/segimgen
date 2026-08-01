import torch

from usimgen.core.flow import (
    FORWARD_FLOW,
    FlowDirection,
    LinearFlowPath,
    SymmetricCoupledFlowPath,
)


def test_linear_flow_path_preserves_source_target_contract() -> None:
    generator = torch.Generator(device="cpu").manual_seed(123)
    source = torch.zeros((2, 1, 1, 1))
    target = torch.full_like(source, 2.0)

    sample = LinearFlowPath(direction=FORWARD_FLOW).sample(
        source=source,
        target=target,
        generator=generator,
    )

    torch.testing.assert_close(
        sample.state,
        sample.time.view(-1, 1, 1, 1) * target,
    )
    torch.testing.assert_close(sample.target_velocity, target - source)


def test_linear_flow_path_respects_reverse_time_velocity() -> None:
    source = torch.zeros((1, 1, 1, 1))
    target = torch.ones_like(source)

    sample = LinearFlowPath(direction=FlowDirection(start=1.0, end=0.0)).sample(
        source=source,
        target=target,
        generator=torch.Generator(device="cpu").manual_seed(1),
    )

    torch.testing.assert_close(sample.target_velocity, source - target)


def test_symmetric_coupled_flow_path_keeps_random_draw_order() -> None:
    image_latent = torch.ones((1, 2, 2, 2))
    mask_latent = torch.full_like(image_latent, 0.5)
    generator = torch.Generator(device="cpu").manual_seed(77)
    reference_generator = torch.Generator(device="cpu").manual_seed(77)
    expected_image_noise = torch.randn(
        image_latent.shape,
        generator=reference_generator,
    )
    expected_mask_noise = torch.randn(
        mask_latent.shape,
        generator=reference_generator,
    )
    expected_time = torch.rand((1,), generator=reference_generator)

    sample = SymmetricCoupledFlowPath(sigma_min=0.1).sample(
        image_latent=image_latent,
        mask_latent=mask_latent,
        generator=generator,
    )

    time_view = expected_time.view(-1, 1, 1, 1)
    retained = 1.0 - 0.9 * time_view
    expected_state = torch.cat(
        [
            retained * expected_image_noise + time_view * image_latent,
            retained * mask_latent + time_view * expected_mask_noise,
        ],
        dim=1,
    )
    expected_velocity = torch.cat(
        [
            image_latent - 0.9 * expected_image_noise,
            expected_mask_noise - 0.9 * mask_latent,
        ],
        dim=1,
    )

    torch.testing.assert_close(sample.time, expected_time)
    torch.testing.assert_close(sample.state, expected_state)
    torch.testing.assert_close(sample.target_velocity, expected_velocity)
