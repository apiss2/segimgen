from usimgen.config.schema import ExperimentConfig, SymmFlowMethodConfig
from usimgen.core.execution import ExecutionContext
from usimgen.core.registry import register_method
from usimgen.methods.common.latent_autoencoder import build_latent_autoencoder
from usimgen.methods.common.symmetric_flow_adapter import SymmetricFlowAdapter
from usimgen.methods.symmflow.model import SymmFlowUNet

SymmFlowAdapter = SymmetricFlowAdapter


def _build_symmflow_adapter(
    config: ExperimentConfig,
    execution_context: ExecutionContext,
) -> SymmetricFlowAdapter:
    method = config.method
    if not isinstance(method, SymmFlowMethodConfig):
        raise TypeError("symmflowにはSymmFlow設定が必要です")

    return SymmetricFlowAdapter(
        config=config,
        execution_context=execution_context,
        method_config_type=SymmFlowMethodConfig,
        model_builder=lambda state_channels, sample_size: SymmFlowUNet(
            state_channels=state_channels,
            sample_size=sample_size,
            unet_config_path=method.unet_config_path,
            null_embedding_path=method.null_embedding_path,
        ),
        autoencoder_builder=build_latent_autoencoder,
        display_name="SymmFlow",
    )


register_method("symmflow", _build_symmflow_adapter)
