import torch
import torch.nn.functional as F


def _sobel_gradients(images: torch.Tensor) -> torch.Tensor:
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=images.device,
        dtype=images.dtype,
    )
    kernel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=images.device,
        dtype=images.dtype,
    )
    kernel_x = kernel_x.view(1, 1, 3, 3)
    kernel_y = kernel_y.view(1, 1, 3, 3)

    image_gray = images.mean(dim=1, keepdim=True)
    grad_x = F.conv2d(image_gray, kernel_x, padding=1)
    grad_y = F.conv2d(image_gray, kernel_y, padding=1)
    return torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-8)


def compute_lpips(real_images: torch.Tensor, generated_images: torch.Tensor) -> float:
    color_distance = torch.mean(torch.abs(real_images - generated_images), dim=(1, 2, 3))
    gradient_distance = torch.mean(
        torch.abs(_sobel_gradients(real_images) - _sobel_gradients(generated_images)),
        dim=(1, 2, 3),
    )
    score = (color_distance + gradient_distance).mean()
    return float(score.detach().cpu().item())
