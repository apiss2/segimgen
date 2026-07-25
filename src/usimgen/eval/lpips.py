import lpips
import torch

from usimgen.utils.image_channels import convert_tensor_image_channels

_LPIPS_MODEL: torch.nn.Module | None = None
_LPIPS_MODEL_DEVICE: torch.device | None = None


def _get_lpips_model(device: torch.device) -> torch.nn.Module:
    global _LPIPS_MODEL
    global _LPIPS_MODEL_DEVICE

    if _LPIPS_MODEL is None or _LPIPS_MODEL_DEVICE != device:
        model = lpips.LPIPS(
            net="alex",
            lpips=True,
            pretrained=True,
            pnet_rand=False,
            eval_mode=True,
            verbose=False,
        ).to(device)
        model.eval()
        _LPIPS_MODEL = model
        _LPIPS_MODEL_DEVICE = device

    return _LPIPS_MODEL


def _prepare_images(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    batch = images.detach().to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    return convert_tensor_image_channels(batch, 3)


def compute_lpips(real_images: torch.Tensor, generated_images: torch.Tensor) -> float:
    if real_images.ndim != 4 or generated_images.ndim != 4:
        raise ValueError("real_images and generated_images must be BCHW tensors")
    if real_images.shape != generated_images.shape:
        raise ValueError("real_images and generated_images must have the same shape")
    if real_images.shape[0] == 0:
        raise ValueError("real_images and generated_images must not be empty")

    device = real_images.device
    model = _get_lpips_model(device)
    real_batch = _prepare_images(real_images, device)
    generated_batch = _prepare_images(generated_images, device)

    with torch.inference_mode():
        distances = model(real_batch, generated_batch, normalize=True)

    return float(distances.mean().cpu().item())
