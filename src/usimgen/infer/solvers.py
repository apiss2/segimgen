from collections.abc import Callable

import torch
from tqdm.auto import tqdm

DiffusionPredictFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
DiffusionStepFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
FlowVelocityFn = Callable[[torch.Tensor, float], torch.Tensor]

SUPPORTED_SAMPLERS_BY_METHOD: dict[str, tuple[str, ...]] = {
    "sdm": ("ddpm", "ddim", "ode_euler", "ode_heun", "dpmpp_2m"),
    "scdm": ("ddpm", "ddim", "ode_euler", "ode_heun", "dpmpp_2m"),
    "controlnet": ("ddpm", "ddim", "ode_euler", "ode_heun", "dpmpp_2m"),
    "scp_diff": ("ddpm", "ddim", "ode_euler", "ode_heun", "dpmpp_2m"),
    "semflow": ("ode_euler", "ode_heun"),
    "symmflow": ("ode_euler", "ode_heun"),
    "symmflow_lite": ("ode_euler", "ode_heun"),
}

DEFAULT_SAMPLER_BY_METHOD: dict[str, str] = {
    "sdm": "ddpm",
    "scdm": "ddpm",
    "controlnet": "ddpm",
    "scp_diff": "ddpm",
    "semflow": "ode_euler",
    "symmflow": "ode_euler",
    "symmflow_lite": "ode_euler",
}


def _with_progress(
    *,
    sampler: str,
    iterable,
    total: int,
    enabled: bool,
):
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


def run_diffusion_sampling(
    *,
    sampler: str,
    latents: torch.Tensor,
    timesteps: torch.Tensor,
    predict_noise: DiffusionPredictFn,
    step_noise: DiffusionStepFn,
    show_progress: bool = True,
) -> torch.Tensor:
    total = len(timesteps)

    if sampler in {"ddpm", "ddim", "ode_euler"}:
        state = latents
        for timestep in _with_progress(
            sampler=sampler,
            iterable=timesteps,
            total=total,
            enabled=show_progress,
        ):
            noise = predict_noise(state, timestep)
            state = step_noise(noise, timestep, state)
        return state

    if sampler == "ode_heun":
        state = latents
        loop = enumerate(timesteps)
        for index, timestep in _with_progress(
            sampler=sampler,
            iterable=loop,
            total=total,
            enabled=show_progress,
        ):
            noise_start = predict_noise(state, timestep)
            if index >= len(timesteps) - 1:
                noise_avg = noise_start
            else:
                next_timestep = timesteps[index + 1]
                predictor = step_noise(noise_start, timestep, state)
                noise_end = predict_noise(predictor, next_timestep)
                noise_avg = 0.5 * (noise_start + noise_end)
            state = step_noise(noise_avg, timestep, state)
        return state

    if sampler == "dpmpp_2m":
        state = latents
        previous_noise: torch.Tensor | None = None
        for timestep in _with_progress(
            sampler=sampler,
            iterable=timesteps,
            total=total,
            enabled=show_progress,
        ):
            noise = predict_noise(state, timestep)
            if previous_noise is None:
                mixed_noise = noise
            else:
                mixed_noise = 0.5 * (3.0 * noise - previous_noise)
            state = step_noise(mixed_noise, timestep, state)
            previous_noise = noise
        return state

    raise ValueError(f"Unsupported diffusion sampler: {sampler}")


def run_flow_sampling(
    *,
    sampler: str,
    state: torch.Tensor,
    steps: int,
    velocity_fn: FlowVelocityFn,
    show_progress: bool = True,
) -> torch.Tensor:
    dt = 1.0 / max(steps, 1)
    index_iter = _with_progress(
        sampler=sampler,
        iterable=range(steps),
        total=steps,
        enabled=show_progress,
    )

    if sampler == "ode_euler":
        current = state
        for index in index_iter:
            time_value = min((index + 0.5) / max(steps, 1), 1.0)
            velocity = velocity_fn(current, time_value)
            current = current + dt * velocity
        return current

    if sampler == "ode_heun":
        current = state
        for index in index_iter:
            time_start = min((index + 0.5) / max(steps, 1), 1.0)
            velocity_start = velocity_fn(current, time_start)
            predictor = current + dt * velocity_start
            time_end = min((index + 1.0) / max(steps, 1), 1.0)
            velocity_end = velocity_fn(predictor, time_end)
            current = current + dt * 0.5 * (velocity_start + velocity_end)
        return current

    raise ValueError(f"Unsupported flow sampler: {sampler}")
