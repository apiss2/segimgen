import numpy as np
import torch
from pytorch_fid.fid_score import calculate_frechet_distance
from pytorch_fid.inception import InceptionV3

from usimgen.utils.image_channels import convert_tensor_image_channels

_FID_DIMS = 2048
_FID_BLOCK_INDEX = InceptionV3.BLOCK_INDEX_BY_DIM[_FID_DIMS]
_FID_MODEL: InceptionV3 | None = None
_FID_MODEL_DEVICE: torch.device | None = None


def resolve_fid_device(device: torch.device | str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _prepare_images(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    batch = images.detach().to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    return convert_tensor_image_channels(batch, 3)


def _get_fid_model(device: torch.device) -> InceptionV3:
    global _FID_MODEL
    global _FID_MODEL_DEVICE

    if _FID_MODEL is None or _FID_MODEL_DEVICE != device:
        model = InceptionV3([_FID_BLOCK_INDEX]).to(device)
        model.eval()
        _FID_MODEL = model
        _FID_MODEL_DEVICE = device

    return _FID_MODEL


def _get_activations(images: torch.Tensor, model: InceptionV3) -> np.ndarray:
    if images.ndim != 4:
        raise ValueError("images must be a 4D BCHW tensor")

    with torch.inference_mode():
        predictions = model(images)[0]

    if predictions.size(2) != 1 or predictions.size(3) != 1:
        predictions = torch.nn.functional.adaptive_avg_pool2d(predictions, output_size=(1, 1))

    return predictions.squeeze(3).squeeze(2).cpu().numpy()


def compute_fid_from_activations(
    real_activations: np.ndarray,
    generated_activations: np.ndarray,
) -> float:
    mean = np.mean(real_activations, axis=0)
    covariance = np.cov(real_activations, rowvar=False)
    mean_generated = np.mean(generated_activations, axis=0)
    covariance_generated = np.cov(generated_activations, rowvar=False)

    fid = calculate_frechet_distance(
        mean,
        covariance,
        mean_generated,
        covariance_generated,
    )

    if fid < 0.0 and abs(fid) < 1e-6:
        return 0.0

    return float(fid)


def compute_fid_activations(
    images: torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray:
    if images.shape[0] == 0:
        raise ValueError("images must not be empty")

    resolved_device = resolve_fid_device(device)
    model = _get_fid_model(resolved_device)
    batch = _prepare_images(images, resolved_device)
    return _get_activations(batch, model)


def compute_fid(
    real_images: torch.Tensor,
    generated_images: torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> float:
    if real_images.shape[0] == 0 or generated_images.shape[0] == 0:
        raise ValueError("real_images and generated_images must not be empty")

    if real_images.shape[1:] != generated_images.shape[1:]:
        raise ValueError(
            "real_images and generated_images must have the same shape except batch size"
        )

    real_activations = compute_fid_activations(real_images, device=device)
    generated_activations = compute_fid_activations(generated_images, device=device)
    return compute_fid_from_activations(real_activations, generated_activations)
