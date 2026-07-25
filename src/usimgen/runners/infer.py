import random
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import functional as TF

from usimgen.config.schema import ExperimentConfig
from usimgen.core.experiment import build_method_adapter
from usimgen.data.builder import build_dataloader
from usimgen.runners._cli import build_common_parser, load_config_from_args


def _save_generated_images(generated_image, output_dir: Path, offset: int) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(generated_image.shape[0]):
        image = generated_image[index].detach().cpu()
        image = ((image + 1.0) / 2.0).clamp(0.0, 1.0)
        pil_image = TF.to_pil_image(image)
        pil_image.save(output_dir / f"sample_{offset + index:06d}.png")
    return generated_image.shape[0]


def _seed_inference(seed: int | None) -> None:
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_infer(config: ExperimentConfig) -> int:
    if config.infer is None:
        raise ValueError("infer config is required for inference")
    if config.method.name == "scp_diff" and not config.infer.checkpoint_path.is_file():
        raise FileNotFoundError(
            "SCP-Diffには学習済みControlNetチェックポイントが必要です: "
            f"{config.infer.checkpoint_path}"
        )

    _seed_inference(config.infer.seed)
    dataloader = build_dataloader(
        config,
        split=config.infer.split,
        seed=config.infer.seed,
        batch_size_override=config.infer.batch_size,
    )
    adapter = build_method_adapter(config)

    if config.infer.checkpoint_path.exists():
        adapter.load_checkpoint(
            str(config.infer.checkpoint_path),
            load_training_state=False,
        )

    total = 0
    for batch in dataloader:
        outputs = adapter.infer(batch, use_ema=config.infer.use_ema)
        if "generated_image" not in outputs:
            raise ValueError("infer output must contain key 'generated_image'")

        total += _save_generated_images(outputs["generated_image"], config.infer.output_dir, total)
        if total >= config.infer.num_samples:
            break

    print(
        f"[infer] generated={total} output_dir={config.infer.output_dir} "
        f"batch_size={config.infer.batch_size}"
    )
    return total


def main() -> None:
    parser = build_common_parser("Infer mask-to-image model")
    args = parser.parse_args()
    config = load_config_from_args(args)
    run_infer(config)


if __name__ == "__main__":
    main()
