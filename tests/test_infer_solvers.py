import pytest
import torch

import usimgen.infer.solvers as solvers
from usimgen.infer.solvers import resolve_sampler, run_diffusion_sampling, run_flow_sampling


def test_resolve_sampler_uses_method_default() -> None:
    assert resolve_sampler("sdm", None) == "ddpm"
    assert resolve_sampler("semflow", None) == "ode_euler"


def test_resolve_sampler_rejects_unsupported_combo() -> None:
    with pytest.raises(ValueError):
        resolve_sampler("semflow", "ddim")


def test_run_flow_sampling_euler_and_heun() -> None:
    initial = torch.zeros(1, 1)

    def _velocity_fn(state: torch.Tensor, t: float) -> torch.Tensor:
        del state, t
        return torch.ones(1, 1)

    euler = run_flow_sampling(
        sampler="ode_euler",
        state=initial.clone(),
        steps=10,
        velocity_fn=_velocity_fn,
    )
    heun = run_flow_sampling(
        sampler="ode_heun",
        state=initial.clone(),
        steps=10,
        velocity_fn=_velocity_fn,
    )

    assert torch.allclose(euler, torch.ones_like(euler), atol=1e-5)
    assert torch.allclose(heun, torch.ones_like(heun), atol=1e-5)


def test_run_diffusion_sampling_variants() -> None:
    latents = torch.zeros(1, 1)
    timesteps = torch.tensor([3, 2, 1, 0], dtype=torch.long)

    def _predict_noise(current: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        del timestep
        return torch.ones_like(current) * 0.5

    def _step_noise(
        noise: torch.Tensor,
        timestep: torch.Tensor,
        current: torch.Tensor,
    ) -> torch.Tensor:
        del timestep
        return current + 0.1 * noise

    out_ddpm = run_diffusion_sampling(
        sampler="ddpm",
        latents=latents.clone(),
        timesteps=timesteps,
        predict_noise=_predict_noise,
        step_noise=_step_noise,
    )
    out_heun = run_diffusion_sampling(
        sampler="ode_heun",
        latents=latents.clone(),
        timesteps=timesteps,
        predict_noise=_predict_noise,
        step_noise=_step_noise,
    )
    out_dpmpp = run_diffusion_sampling(
        sampler="dpmpp_2m",
        latents=latents.clone(),
        timesteps=timesteps,
        predict_noise=_predict_noise,
        step_noise=_step_noise,
    )

    assert out_ddpm.shape == latents.shape
    assert out_heun.shape == latents.shape
    assert out_dpmpp.shape == latents.shape


def test_run_diffusion_sampling_uses_progress_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    latents = torch.zeros(1, 1)
    timesteps = torch.tensor([2, 1, 0], dtype=torch.long)

    calls: list[tuple[str, int]] = []

    def _fake_tqdm(iterable, *, total, desc, leave, dynamic_ncols):  # noqa: ANN001
        calls.append((desc, total))
        del leave, dynamic_ncols
        return iterable

    monkeypatch.setattr(solvers, "tqdm", _fake_tqdm)

    def _predict_noise(current: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        del timestep
        return torch.ones_like(current)

    def _step_noise(
        noise: torch.Tensor,
        timestep: torch.Tensor,
        current: torch.Tensor,
    ) -> torch.Tensor:
        del timestep
        return current + noise

    _ = run_diffusion_sampling(
        sampler="ddpm",
        latents=latents,
        timesteps=timesteps,
        predict_noise=_predict_noise,
        step_noise=_step_noise,
    )

    assert calls == [("sampling:ddpm", 3)]


def test_run_flow_sampling_progress_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def _fake_tqdm(iterable, *, total, desc, leave, dynamic_ncols):  # noqa: ANN001
        nonlocal calls
        calls += 1
        del total, desc, leave, dynamic_ncols
        return iterable

    monkeypatch.setattr(solvers, "tqdm", _fake_tqdm)

    def _velocity_fn(state: torch.Tensor, t: float) -> torch.Tensor:
        del t
        return torch.ones_like(state)

    _ = run_flow_sampling(
        sampler="ode_euler",
        state=torch.zeros(1, 1),
        steps=4,
        velocity_fn=_velocity_fn,
        show_progress=False,
    )

    assert calls == 0
