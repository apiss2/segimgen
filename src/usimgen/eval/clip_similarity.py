import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF

from usimgen.utils.image_channels import convert_tensor_image_channels

_DEFAULT_CLIP_MODEL_NAME_OR_PATH = "openai/clip-vit-base-patch32"
_CLIP_MODEL = None
_CLIP_PREPROCESS = None
_CLIP_MODEL_DEVICE: torch.device | None = None
_CLIP_MODEL_NAME: str | None = None

_OPEN_CLIP_MODEL_MAP: dict[str, tuple[str, str]] = {
    "openai/clip-vit-base-patch32": ("ViT-B-32-quickgelu", "openai"),
    "openai/clip-vit-large-patch14": ("ViT-L-14-quickgelu", "openai"),
}


def resolve_clip_device(device: torch.device | str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _prepare_images(images: torch.Tensor) -> torch.Tensor:
    if images.ndim != 4:
        raise ValueError("images must be a 4D BCHW tensor")
    batch = images.detach().to(dtype=torch.float32).clamp(0.0, 1.0)
    return convert_tensor_image_channels(batch, 3)


def _load_clip_components(device: torch.device, model_name_or_path: str):
    global _CLIP_MODEL
    global _CLIP_PREPROCESS
    global _CLIP_MODEL_DEVICE
    global _CLIP_MODEL_NAME

    if (
        _CLIP_MODEL is not None
        and _CLIP_PREPROCESS is not None
        and _CLIP_MODEL_DEVICE == device
        and _CLIP_MODEL_NAME == model_name_or_path
    ):
        return _CLIP_MODEL, _CLIP_PREPROCESS

    model_name, pretrained = _resolve_open_clip_spec(model_name_or_path)

    try:
        import open_clip
    except ImportError as exc:  # pragma: no cover - depends on runtime env
        raise ValueError(
            "CLIP similarity requires open-clip-torch to be installed. Run uv sync first."
        ) from exc

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name=model_name,
        pretrained=pretrained,
        device=device,
    )
    model.eval()

    _CLIP_MODEL = model
    _CLIP_PREPROCESS = preprocess
    _CLIP_MODEL_DEVICE = device
    _CLIP_MODEL_NAME = model_name_or_path
    return model, preprocess


def _resolve_open_clip_spec(model_name_or_path: str) -> tuple[str, str]:
    if model_name_or_path in _OPEN_CLIP_MODEL_MAP:
        return _OPEN_CLIP_MODEL_MAP[model_name_or_path]

    if ":" in model_name_or_path:
        model_name, pretrained = model_name_or_path.split(":", maxsplit=1)
        if model_name and pretrained:
            return model_name, pretrained

    supported = ", ".join(sorted(_OPEN_CLIP_MODEL_MAP))
    raise ValueError(
        "Unsupported CLIP model name. Use one of: "
        f"{supported}, or provide 'model_name:pretrained' for open_clip."
    )


def compute_clip_image_features(
    images: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    model_name_or_path: str = _DEFAULT_CLIP_MODEL_NAME_OR_PATH,
) -> torch.Tensor:
    if images.shape[0] == 0:
        raise ValueError("images must not be empty")

    resolved_device = resolve_clip_device(device)
    model, preprocess = _load_clip_components(resolved_device, model_name_or_path)
    prepared = _prepare_images(images)
    pil_images = [TF.to_pil_image(image.cpu()) for image in prepared]
    pixel_values = torch.stack([preprocess(image) for image in pil_images], dim=0).to(
        resolved_device
    )

    with torch.inference_mode():
        features = model.encode_image(pixel_values)
    return F.normalize(features, dim=-1)


def compute_clip_similarity(
    real_images: torch.Tensor,
    generated_images: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    model_name_or_path: str = _DEFAULT_CLIP_MODEL_NAME_OR_PATH,
) -> float:
    if real_images.shape[0] == 0 or generated_images.shape[0] == 0:
        raise ValueError("real_images and generated_images must not be empty")
    if real_images.shape != generated_images.shape:
        raise ValueError("real_images and generated_images must have the same shape")

    real_features = compute_clip_image_features(
        real_images,
        device=device,
        model_name_or_path=model_name_or_path,
    )
    generated_features = compute_clip_image_features(
        generated_images,
        device=device,
        model_name_or_path=model_name_or_path,
    )
    similarity = torch.sum(real_features * generated_features, dim=-1).mean()
    return float(similarity.detach().cpu().item())
