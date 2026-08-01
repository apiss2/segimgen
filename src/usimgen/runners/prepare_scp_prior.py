import torch

from usimgen.config.schema import ExperimentConfig, SCPDiffMethodConfig
from usimgen.data.builder import build_dataloader
from usimgen.methods.common.latent_autoencoder import LatentAutoencoder
from usimgen.methods.scp_diff.prior import (
    SCPPriorAccumulator,
    SCPPriorStatistics,
    normalize_vae_source,
    save_scp_prior,
)
from usimgen.runners._cli import build_common_parser, load_config_from_args


@torch.inference_mode()
def run_prepare_scp_prior(config: ExperimentConfig) -> SCPPriorStatistics:
    prior_config = config.scp_prior
    if prior_config is None:
        raise ValueError("scp_prior設定が必要です")
    method = config.method
    if not isinstance(method, SCPDiffMethodConfig):
        raise TypeError("SCP-Diff事前分布の作成にはSCP-Diff設定が必要です")

    split = prior_config.split or config.train.train_split
    data_config = config
    if config.data.augment_enabled:
        if not prior_config.disable_augmentation:
            raise ValueError(
                "事前分布作成では画像拡張を使用できません。"
                "scp_prior.disable_augmentation: trueを指定してください"
            )
        data_config = config.model_copy(
            update={"data": config.data.model_copy(update={"augment_enabled": False})}
        )

    dataloader = build_dataloader(
        data_config,
        split=split,
        batch_size_override=prior_config.batch_size,
        shuffle_override=False,
        drop_last_override=False,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autoencoder = LatentAutoencoder(
        pretrained_model_name_or_path=method.vae_pretrained_model_name_or_path,
        subfolder=method.vae_subfolder,
        freeze=True,
        image_channels=config.data.image_channels,
    ).to(device)
    autoencoder.eval()

    accumulator = SCPPriorAccumulator(
        num_classes=config.data.num_classes,
        ignore_index=config.data.ignore_index,
        minimum_sample_count=prior_config.minimum_sample_count,
        minimum_variance=prior_config.minimum_variance,
    )
    for batch in dataloader:
        if "image" not in batch or "mask_index" not in batch:
            raise ValueError("データセット出力にはimageとmask_indexが必要です")
        image = batch["image"].to(device)
        latents = autoencoder.encode_mode(image)
        if latents.shape[1] != autoencoder.latent_channels:
            raise ValueError(
                "VAE潜在チャンネル数がencode_modeの出力と一致しません: "
                f"{latents.shape[1]} != {autoencoder.latent_channels}"
            )
        accumulator.update(latents, batch["mask_index"])

    statistics = accumulator.finalize(
        {
            "dataset": config.data.dataset,
            "split": split,
            "vae": {
                "source": normalize_vae_source(method.vae_pretrained_model_name_or_path),
                "subfolder": method.vae_subfolder,
            },
            "vae_scaling_factor": autoencoder.scaling_factor,
        }
    )
    npz_path, json_path = save_scp_prior(
        statistics,
        prior_config.output_path,
        overwrite=prior_config.overwrite,
    )
    print(
        f"[scp-prior] images={statistics.metadata['image_count']} "
        f"latent_shape={tuple(statistics.metadata['latent_shape'])} "
        f"npz={npz_path} json={json_path}"
    )
    return statistics


def main() -> None:
    parser = build_common_parser("Prepare SCP-Diff latent prior statistics")
    args = parser.parse_args()
    config = load_config_from_args(args)
    run_prepare_scp_prior(config)


if __name__ == "__main__":
    main()
