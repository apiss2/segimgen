import torch

from usimgen.config.schema import ExperimentConfig, SCPPriorPreparationConfig
from usimgen.data.builder import build_dataloader
from usimgen.methods.common.latent_autoencoder import LatentAutoencoder
from usimgen.methods.scp_diff.prior import (
    SCPPriorAccumulator,
    SCPPriorStatistics,
    normalize_vae_source,
    save_scp_prior,
)
from usimgen.runners._cli import build_common_parser, load_config_from_args

_DEFAULT_VAE_SOURCE = "stabilityai/sd-vae-ft-mse"


def _resolve_vae_settings(
    config: ExperimentConfig,
    prior_config: SCPPriorPreparationConfig,
) -> tuple[str, str | None]:
    method_source = config.method.params.get("vae_pretrained_model_name_or_path")
    configured_source = prior_config.vae_pretrained_model_name_or_path
    if (
        configured_source is not None
        and method_source is not None
        and str(method_source) != configured_source
    ):
        raise ValueError(
            "scp_priorとmethod.paramsのVAE識別情報が一致しません: "
            f"{configured_source} != {method_source}"
        )
    source = configured_source or str(method_source or _DEFAULT_VAE_SOURCE)

    method_subfolder_raw = config.method.params.get("vae_subfolder")
    method_subfolder = (
        str(method_subfolder_raw)
        if isinstance(method_subfolder_raw, str) and method_subfolder_raw
        else None
    )
    configured_subfolder = prior_config.vae_subfolder
    if (
        configured_subfolder is not None
        and method_subfolder is not None
        and configured_subfolder != method_subfolder
    ):
        raise ValueError(
            "scp_priorとmethod.paramsのVAEサブフォルダが一致しません: "
            f"{configured_subfolder} != {method_subfolder}"
        )
    return source, configured_subfolder or method_subfolder


@torch.inference_mode()
def run_prepare_scp_prior(config: ExperimentConfig) -> SCPPriorStatistics:
    prior_config = config.scp_prior
    if prior_config is None:
        raise ValueError("scp_prior設定が必要です")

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
    vae_source, vae_subfolder = _resolve_vae_settings(config, prior_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autoencoder = LatentAutoencoder(
        pretrained_model_name_or_path=vae_source,
        subfolder=vae_subfolder,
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
                "source": normalize_vae_source(vae_source),
                "subfolder": vae_subfolder,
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
