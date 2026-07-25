from collections.abc import Callable, Iterable

import torch
from diffusers import (
    DDIMScheduler,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    HeunDiscreteScheduler,
)
from tqdm.auto import tqdm

DiffusionPredictFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
FlowVelocityFn = Callable[[torch.Tensor, float], torch.Tensor]
type DiffusionScheduler = (
    DDPMScheduler
    | DDIMScheduler
    | EulerDiscreteScheduler
    | HeunDiscreteScheduler
    | DPMSolverMultistepScheduler
)

SUPPORTED_SAMPLERS_BY_METHOD: dict[str, tuple[str, ...]] = {
    "sdm": ("ddpm", "ddim", "euler_discrete", "heun_discrete", "dpmpp_2m"),
    "scdm": ("ddpm", "ddim", "euler_discrete", "heun_discrete", "dpmpp_2m"),
    "controlnet": ("ddpm", "ddim", "euler_discrete", "heun_discrete", "dpmpp_2m"),
    "scp_diff": ("ddpm", "ddim", "euler_discrete", "heun_discrete", "dpmpp_2m"),
    "semflow": ("euler", "heun"),
    "symmflow": ("euler", "heun"),
    "symmflow_lite": ("euler", "heun"),
}

DEFAULT_SAMPLER_BY_METHOD: dict[str, str] = {
    "sdm": "ddpm",
    "scdm": "ddpm",
    "controlnet": "ddpm",
    "scp_diff": "ddpm",
    "semflow": "euler",
    "symmflow": "euler",
    "symmflow_lite": "euler",
}

_DIFFUSION_SCHEDULER_CLASSES = {
    "ddpm": DDPMScheduler,
    "ddim": DDIMScheduler,
    "euler_discrete": EulerDiscreteScheduler,
    "heun_discrete": HeunDiscreteScheduler,
    "dpmpp_2m": DPMSolverMultistepScheduler,
}


def _with_progress(
    *,
    sampler: str,
    iterable: Iterable,
    total: int,
    enabled: bool,
) -> Iterable:
    if not enabled:
        return iterable
    return tqdm(
        iterable,
        total=total,
        desc=f"sampling:{sampler}",
        leave=False,
        dynamic_ncols=True,
    )


def resolve_sampler(method_name: str, sampler: str | None) -> str:
    if sampler is None:
        return DEFAULT_SAMPLER_BY_METHOD[method_name]

    normalized = sampler.lower()
    supported = SUPPORTED_SAMPLERS_BY_METHOD[method_name]
    if normalized not in supported:
        choices = ", ".join(supported)
        raise ValueError(
            f"Unsupported sampler '{sampler}' for method '{method_name}'. Supported: {choices}"
        )
    return normalized


def build_diffusion_scheduler(
    *,
    sampler: str,
    training_scheduler: DDPMScheduler,
    solver_order: int = 2,
) -> DiffusionScheduler:
    """学習用スケジューラの設定から推論用スケジューラを構築する。"""
    if sampler not in _DIFFUSION_SCHEDULER_CLASSES:
        raise ValueError(f"Unsupported diffusion sampler: {sampler}")

    scheduler_class = _DIFFUSION_SCHEDULER_CLASSES[sampler]
    if sampler == "dpmpp_2m":
        if not 1 <= solver_order <= 3:
            raise ValueError("solver_orderは1以上3以下で指定してください")
        return scheduler_class.from_config(
            training_scheduler.config,
            algorithm_type="dpmsolver++",
            solver_order=solver_order,
        )
    return scheduler_class.from_config(training_scheduler.config)


def build_inference_generator(
    *,
    device: torch.device,
    seed: int | None,
) -> torch.Generator | None:
    if seed is None:
        return None
    return torch.Generator(device=device).manual_seed(seed)


def run_diffusion_sampling(
    *,
    sampler: str,
    scheduler: DiffusionScheduler,
    latents: torch.Tensor,
    predict_noise: DiffusionPredictFn,
    generator: torch.Generator | None = None,
    eta: float = 0.0,
    timesteps: torch.Tensor | None = None,
    show_progress: bool = True,
) -> torch.Tensor:
    """Diffusersスケジューラの規約に従って拡散サンプリングを実行する。"""
    inference_timesteps = scheduler.timesteps if timesteps is None else timesteps
    state = latents
    for timestep in _with_progress(
        sampler=sampler,
        iterable=inference_timesteps,
        total=len(inference_timesteps),
        enabled=show_progress,
    ):
        model_input = scheduler.scale_model_input(state, timestep)
        noise = predict_noise(model_input, timestep)

        if sampler == "ddpm":
            state = scheduler.step(
                noise,
                timestep,
                state,
                generator=generator,
            ).prev_sample
        elif sampler == "ddim":
            state = scheduler.step(
                noise,
                timestep,
                state,
                eta=eta,
                use_clipped_model_output=bool(scheduler.config.clip_sample),
                generator=generator,
            ).prev_sample
        elif sampler == "euler_discrete":
            state = scheduler.step(
                noise,
                timestep,
                state,
                generator=generator,
            ).prev_sample
        elif sampler == "heun_discrete":
            state = scheduler.step(noise, timestep, state).prev_sample
        elif sampler == "dpmpp_2m":
            state = scheduler.step(
                noise,
                timestep,
                state,
                generator=generator,
            ).prev_sample
        else:
            raise ValueError(f"Unsupported diffusion sampler: {sampler}")
    return state


def run_flow_sampling(
    *,
    sampler: str,
    state: torch.Tensor,
    steps: int,
    velocity_fn: FlowVelocityFn,
    show_progress: bool = True,
) -> torch.Tensor:
    """学習時と同じ向きで t=0 から t=1 までFlow ODEを積分する。"""
    if steps < 1:
        raise ValueError("stepsは1以上で指定してください")

    dt = 1.0 / steps
    index_iter = _with_progress(
        sampler=sampler,
        iterable=range(steps),
        total=steps,
        enabled=show_progress,
    )

    if sampler == "euler":
        current = state
        for index in index_iter:
            time_value = index / steps
            velocity = velocity_fn(current, time_value)
            current = current + dt * velocity
        return current

    if sampler == "heun":
        current = state
        for index in index_iter:
            time_start = index / steps
            velocity_start = velocity_fn(current, time_start)
            predictor = current + dt * velocity_start
            time_end = (index + 1) / steps
            velocity_end = velocity_fn(predictor, time_end)
            current = current + dt * 0.5 * (velocity_start + velocity_end)
        return current

    raise ValueError(f"Unsupported flow sampler: {sampler}")
