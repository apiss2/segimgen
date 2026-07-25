from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from usimgen.config.schema import ExperimentConfig
from usimgen.core.execution import ExecutionContext
from usimgen.core.interfaces import Batch, MethodAdapter, ScalarMetrics, TrainStepResult
from usimgen.core.registry import register_method
from usimgen.infer.solvers import resolve_sampler, run_flow_sampling
from usimgen.methods.common.ema import ModuleEMA
from usimgen.methods.common.latent_autoencoder import LatentAutoencoder
from usimgen.methods.common.optimization import TrainOptimizationController
from usimgen.methods.semflow.model import SemFlowUNet
from usimgen.utils.image_channels import convert_tensor_image_channels


@dataclass
class SemFlowAdapter(MethodAdapter):
    config: ExperimentConfig
    execution_context: ExecutionContext
    device: torch.device = field(init=False)
    autoencoder: LatentAutoencoder = field(init=False)
    model: SemFlowUNet = field(init=False)
    image_channels: int = field(default=3, init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    latent_channels: int = field(default=4, init=False)
    freeze_vae: bool = field(default=True, init=False)
    ema: ModuleEMA = field(init=False)
    ema_enabled: bool = field(default=False, init=False)
    ema_use_for_infer: bool = field(default=False, init=False)
    optimization: TrainOptimizationController = field(init=False)

    def _semantic_to_mask_image(self, semantic_map: torch.Tensor) -> torch.Tensor:
        if semantic_map.shape[1] <= 1:
            base = semantic_map[:, :1, :, :]
        else:
            class_index = torch.argmax(semantic_map, dim=1, keepdim=True).float()
            denom = float(max(semantic_map.shape[1] - 1, 1))
            base = class_index / denom
        return convert_tensor_image_channels(base * 2.0 - 1.0, self.image_channels)

    def build(self) -> None:
        self.device = self.execution_context.device

        num_classes = self.config.data.num_classes
        self.image_channels = int(self.config.data.image_channels)
        model_channels = int(self.config.method.params.get("model_channels", 64))
        self.ema_enabled = bool(self.config.method.params.get("ema_enabled", False))
        self.ema_use_for_infer = bool(
            self.config.method.params.get("ema_use_for_infer", self.ema_enabled)
        )
        ema_decay = float(self.config.method.params.get("ema_decay", 0.999))
        self.ema = ModuleEMA(decay=ema_decay, enabled=self.ema_enabled)
        vae_model_id = str(
            self.config.method.params.get(
                "vae_pretrained_model_name_or_path",
                "stabilityai/sd-vae-ft-mse",
            )
        )
        vae_subfolder_raw = self.config.method.params.get("vae_subfolder", "")
        vae_subfolder = str(vae_subfolder_raw) if isinstance(vae_subfolder_raw, str) else ""
        self.freeze_vae = bool(self.config.method.params.get("freeze_vae", True))

        self.autoencoder = LatentAutoencoder(
            pretrained_model_name_or_path=vae_model_id,
            subfolder=vae_subfolder if vae_subfolder else None,
            freeze=self.freeze_vae,
            image_channels=self.image_channels,
        ).to(self.device)
        self.latent_channels = self.autoencoder.latent_channels
        latent_sample_size = max(self.config.data.image_size // 8, 1)

        self.model = SemFlowUNet(
            latent_channels=self.latent_channels,
            cond_channels=num_classes,
            model_channels=model_channels,
            sample_size=latent_sample_size,
        ).to(self.device)
        self.ema.initialize(self.model)

        trainable_params = list(self.model.parameters())
        if not self.freeze_vae:
            trainable_params.extend(self.autoencoder.parameters())

        self.optimizer = torch.optim.AdamW(trainable_params, lr=self.config.train.learning_rate)
        self.optimization = TrainOptimizationController(
            optimizer=self.optimizer,
            train_config=self.config.train,
            execution_context=self.execution_context,
        )

    def _sample_flow_batch(
        self,
        z_target: torch.Tensor,
        z_source: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = torch.rand(
            (z_target.shape[0],),
            device=z_target.device,
            generator=self.execution_context.generator,
        )
        t_view = t.view(-1, 1, 1, 1)
        x_t = t_view * z_target + (1.0 - t_view) * z_source
        target_velocity = z_target - z_source
        timestep_index = torch.clamp((t * 999.0).long(), min=0, max=999)
        return x_t, target_velocity, timestep_index

    def train_step(self, batch: Batch) -> TrainStepResult:
        self.model.train()
        self.autoencoder.train(not self.freeze_vae)

        image = batch["image"].to(self.device)
        semantic_map = batch["semantic_map"].to(self.device)
        mask_image = self._semantic_to_mask_image(semantic_map)

        with self.execution_context.autocast():
            if self.freeze_vae:
                with torch.no_grad():
                    z_target = self.autoencoder.encode(
                        image,
                        generator=self.execution_context.generator,
                    )
                    z_source = self.autoencoder.encode(
                        mask_image,
                        generator=self.execution_context.generator,
                    )
            else:
                z_target = self.autoencoder.encode(
                    image,
                    generator=self.execution_context.generator,
                )
                z_source = self.autoencoder.encode(
                    mask_image,
                    generator=self.execution_context.generator,
                )

            x_t, target_velocity, timestep_index = self._sample_flow_batch(z_target, z_source)
            pred_velocity = self.model(x_t, timestep_index, semantic_map)
            loss = F.mse_loss(pred_velocity, target_velocity)

        result = self.optimization.backward_step(
            loss,
            metrics={"loss": self.execution_context.metric_value(loss)},
            sample_count=int(image.shape[0]),
        )
        if result.did_optimizer_step:
            self.ema.update(self.model)
        return result

    @torch.inference_mode()
    def validation_step(self, batch: Batch) -> ScalarMetrics:
        self.model.eval()
        self.autoencoder.eval()

        image = batch["image"].to(self.device)
        semantic_map = batch["semantic_map"].to(self.device)
        mask_image = self._semantic_to_mask_image(semantic_map)

        with self.execution_context.autocast():
            z_target = self.autoencoder.encode(
                image,
                generator=self.execution_context.generator,
            )
            z_source = self.autoencoder.encode(
                mask_image,
                generator=self.execution_context.generator,
            )
            x_t, target_velocity, timestep_index = self._sample_flow_batch(z_target, z_source)
            pred_velocity = self.model(x_t, timestep_index, semantic_map)
            loss = F.mse_loss(pred_velocity, target_velocity)
        return {"loss": self.execution_context.metric_value(loss)}

    @torch.inference_mode()
    def infer(
        self,
        batch: Batch,
        use_ema: bool | None = None,
        *,
        initial_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if initial_noise is not None:
            raise ValueError("SemFlow はノイズではなくマスク潜在表現を初期状態として使用します")

        self.model.eval()
        self.autoencoder.eval()
        apply_ema = self.ema_use_for_infer if use_ema is None else use_ema
        if apply_ema:
            self.ema.apply(self.model)

        try:
            semantic_map = batch["semantic_map"].to(self.device)
            mask_image = self._semantic_to_mask_image(semantic_map)

            with self.execution_context.autocast():
                z_source = self.autoencoder.encode(
                    mask_image,
                    generator=self.execution_context.generator,
                )
            z_source = z_source.float()

            batch_size = semantic_map.shape[0]

            steps = 20
            if self.config.infer is not None:
                steps = self.config.infer.num_inference_steps
            sampler = resolve_sampler(
                self.config.method.name,
                self.config.infer.sampler if self.config.infer is not None else None,
            )

            def _velocity_fn(current_state: torch.Tensor, t_value: float) -> torch.Tensor:
                timestep_index = torch.full(
                    (batch_size,),
                    fill_value=int(t_value * 999),
                    device=self.device,
                    dtype=torch.long,
                )
                with self.execution_context.autocast():
                    velocity = self.model(current_state, timestep_index, semantic_map)
                return velocity.to(dtype=current_state.dtype)

            state = run_flow_sampling(
                sampler=sampler,
                state=z_source.clone(),
                steps=steps,
                velocity_fn=_velocity_fn,
            )

            with self.execution_context.autocast():
                generated_image = self.autoencoder.decode(state).clamp(-1.0, 1.0)
            return {"generated_image": generated_image.detach().float().cpu()}
        finally:
            if apply_ema:
                self.ema.restore(self.model)


def _build_semflow_adapter(
    config: ExperimentConfig,
    execution_context: ExecutionContext,
) -> SemFlowAdapter:
    return SemFlowAdapter(config=config, execution_context=execution_context)


register_method("semflow", _build_semflow_adapter)
