import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from diffusers import (
    DDIMScheduler,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    HeunDiscreteScheduler,
)
from pydantic import ValidationError

import usimgen.infer.solvers as solvers
from usimgen.config.schema import InferConfig
from usimgen.core.flow import FORWARD_FLOW, FlowDirection
from usimgen.infer.solvers import (
    build_diffusion_scheduler,
    resolve_sampler,
    run_diffusion_sampling,
    run_flow_sampling,
)


def _training_scheduler() -> DDPMScheduler:
    return DDPMScheduler(
        num_train_timesteps=20,
        beta_schedule="linear",
        prediction_type="epsilon",
        clip_sample=True,
    )


def test_resolve_sampler_uses_method_default() -> None:
    assert resolve_sampler("sdm", None) == "ddpm"
    assert resolve_sampler("semflow", None) == "euler"


def test_resolve_sampler_rejects_unsupported_combo() -> None:
    with pytest.raises(ValueError):
        resolve_sampler("semflow", "ddim")


@pytest.mark.parametrize(
    ("sampler", "expected_class"),
    [
        ("ddpm", DDPMScheduler),
        ("ddim", DDIMScheduler),
        ("euler_discrete", EulerDiscreteScheduler),
        ("heun_discrete", HeunDiscreteScheduler),
        ("dpmpp_2m", DPMSolverMultistepScheduler),
    ],
)
def test_build_diffusion_scheduler_selects_diffusers_class(
    sampler: str,
    expected_class: type,
) -> None:
    scheduler = build_diffusion_scheduler(
        sampler=sampler,
        training_scheduler=_training_scheduler(),
    )

    assert type(scheduler) is expected_class
    assert scheduler.config.num_train_timesteps == 20
    assert scheduler.config.prediction_type == "epsilon"


def test_build_dpmpp_scheduler_applies_algorithm_and_order() -> None:
    scheduler = build_diffusion_scheduler(
        sampler="dpmpp_2m",
        training_scheduler=_training_scheduler(),
        solver_order=3,
    )

    assert scheduler.config.algorithm_type == "dpmsolver++"
    assert scheduler.config.solver_order == 3


@pytest.mark.parametrize("solver_order", [0, 4])
def test_infer_config_rejects_unsupported_solver_order(solver_order: int) -> None:
    with pytest.raises(ValidationError):
        InferConfig(
            checkpoint_path=Path("dummy.pt"),
            sampler="dpmpp_2m",
            solver_order=solver_order,
        )


def test_infer_config_rejects_solver_order_for_other_sampler() -> None:
    with pytest.raises(ValidationError, match="solver_order"):
        InferConfig(
            checkpoint_path=Path("dummy.pt"),
            sampler="ddpm",
            solver_order=3,
        )


@pytest.mark.parametrize("sampler", ["ddpm", "euler_discrete", "heun_discrete", "dpmpp_2m"])
def test_infer_config_rejects_nonzero_eta_for_non_ddim(sampler: str) -> None:
    with pytest.raises(ValidationError, match="eta"):
        InferConfig(
            checkpoint_path=Path("dummy.pt"),
            sampler=sampler,
            eta=0.5,
        )


@pytest.mark.parametrize(
    ("sampler", "accepts_generator"),
    [
        ("ddpm", True),
        ("ddim", True),
        ("euler_discrete", True),
        ("heun_discrete", False),
        ("dpmpp_2m", True),
    ],
)
def test_diffusion_sampling_scales_every_model_input_and_preserves_tensor(
    sampler: str,
    accepts_generator: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_diffusion_scheduler(
        sampler=sampler,
        training_scheduler=_training_scheduler(),
    )
    scheduler.set_timesteps(3, device=torch.device("cpu"))
    expected_timesteps = scheduler.timesteps.clone()
    scale_calls: list[torch.Tensor] = []
    step_calls: list[dict[str, object]] = []

    def _scale_model_input(sample: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        scale_calls.append(timestep.clone())
        return sample + 1.0

    def _step(
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
        **kwargs,
    ) -> SimpleNamespace:
        assert torch.equal(model_output, torch.full_like(model_output, 2.0))
        step_calls.append(kwargs)
        return SimpleNamespace(prev_sample=sample)

    monkeypatch.setattr(scheduler, "scale_model_input", _scale_model_input)
    monkeypatch.setattr(scheduler, "step", _step)
    generator = torch.Generator(device="cpu").manual_seed(123)

    def _predict_noise(model_input: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        del timestep
        return model_input * 2.0

    latents = torch.zeros((1, 2, 3, 4), dtype=torch.float32)
    result = run_diffusion_sampling(
        sampler=sampler,
        scheduler=scheduler,
        latents=latents,
        predict_noise=_predict_noise,
        generator=generator,
        eta=0.25 if sampler == "ddim" else 0.0,
        show_progress=False,
    )

    assert result.shape == latents.shape
    assert result.dtype == latents.dtype
    assert len(scale_calls) == len(expected_timesteps)
    assert torch.equal(torch.stack(scale_calls), expected_timesteps)
    assert len(step_calls) == len(expected_timesteps)
    assert all(("generator" in call) is accepts_generator for call in step_calls)
    assert all(("eta" in call) is (sampler == "ddim") for call in step_calls)
    if sampler == "ddim":
        assert all(call["eta"] == 0.25 for call in step_calls)
    else:
        assert all("eta" not in call for call in step_calls)


@pytest.mark.parametrize("sampler", ["euler", "heun"])
@pytest.mark.parametrize("steps", [0, -1])
def test_flow_sampling_rejects_invalid_steps(sampler: str, steps: int) -> None:
    with pytest.raises(ValueError, match="steps"):
        run_flow_sampling(
            sampler=sampler,
            state=torch.zeros(1),
            steps=steps,
            direction=FORWARD_FLOW,
            velocity_fn=lambda state, time: state + time,
        )


def test_flow_sampling_uses_standard_euler_and_heun_times() -> None:
    euler_times: list[float] = []
    heun_times: list[float] = []

    def _euler_velocity(state: torch.Tensor, time: float) -> torch.Tensor:
        del state
        euler_times.append(time)
        return torch.tensor([time])

    def _heun_velocity(state: torch.Tensor, time: float) -> torch.Tensor:
        del state
        heun_times.append(time)
        return torch.tensor([time])

    euler = run_flow_sampling(
        sampler="euler",
        state=torch.zeros(1),
        steps=4,
        direction=FORWARD_FLOW,
        velocity_fn=_euler_velocity,
        show_progress=False,
    )
    heun = run_flow_sampling(
        sampler="heun",
        state=torch.zeros(1),
        steps=4,
        direction=FORWARD_FLOW,
        velocity_fn=_heun_velocity,
        show_progress=False,
    )

    assert euler_times == [0.0, 0.25, 0.5, 0.75]
    assert heun_times == [0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0]
    assert euler.item() == pytest.approx(0.375)
    assert heun.item() == pytest.approx(0.5)


def test_euler_error_decreases_as_steps_increase() -> None:
    def _velocity(state: torch.Tensor, time: float) -> torch.Tensor:
        del time
        return state

    coarse = run_flow_sampling(
        sampler="euler",
        state=torch.ones(1, dtype=torch.float64),
        steps=4,
        direction=FORWARD_FLOW,
        velocity_fn=_velocity,
        show_progress=False,
    )
    fine = run_flow_sampling(
        sampler="euler",
        state=torch.ones(1, dtype=torch.float64),
        steps=32,
        direction=FORWARD_FLOW,
        velocity_fn=_velocity,
        show_progress=False,
    )

    assert abs(fine.item() - math.e) < abs(coarse.item() - math.e)


def test_heun_error_is_smaller_than_euler_at_same_step_count() -> None:
    def _velocity(state: torch.Tensor, time: float) -> torch.Tensor:
        del time
        return state

    euler = run_flow_sampling(
        sampler="euler",
        state=torch.ones(1, dtype=torch.float64),
        steps=8,
        direction=FORWARD_FLOW,
        velocity_fn=_velocity,
        show_progress=False,
    )
    heun = run_flow_sampling(
        sampler="heun",
        state=torch.ones(1, dtype=torch.float64),
        steps=8,
        direction=FORWARD_FLOW,
        velocity_fn=_velocity,
        show_progress=False,
    )

    assert abs(heun.item() - math.e) < abs(euler.item() - math.e)


def test_run_diffusion_sampling_uses_progress_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = build_diffusion_scheduler(
        sampler="ddpm",
        training_scheduler=_training_scheduler(),
    )
    scheduler.set_timesteps(3, device=torch.device("cpu"))
    calls: list[tuple[str, int]] = []

    def _fake_tqdm(iterable, *, total, desc, leave, dynamic_ncols):  # noqa: ANN001
        calls.append((desc, total))
        del leave, dynamic_ncols
        return iterable

    monkeypatch.setattr(solvers, "tqdm", _fake_tqdm)
    monkeypatch.setattr(
        scheduler,
        "step",
        lambda model_output, timestep, sample, **kwargs: SimpleNamespace(prev_sample=sample),
    )

    run_diffusion_sampling(
        sampler="ddpm",
        scheduler=scheduler,
        latents=torch.zeros(1),
        predict_noise=lambda model_input, timestep: torch.zeros_like(model_input),
    )

    assert calls == [("sampling:ddpm", 3)]


def test_run_flow_sampling_progress_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def _fake_tqdm(iterable, *, total, desc, leave, dynamic_ncols):  # noqa: ANN001
        nonlocal calls
        calls += 1
        del total, desc, leave, dynamic_ncols
        return iterable

    monkeypatch.setattr(solvers, "tqdm", _fake_tqdm)

    run_flow_sampling(
        sampler="euler",
        state=torch.zeros(1, 1),
        steps=4,
        direction=FORWARD_FLOW,
        velocity_fn=lambda state, time: torch.ones_like(state),
        show_progress=False,
    )

    assert calls == 0


def test_flow_sampling_uses_explicit_reverse_direction() -> None:
    times: list[float] = []

    result = run_flow_sampling(
        sampler="euler",
        state=torch.ones(1),
        steps=2,
        direction=FlowDirection(start=1.0, end=0.0),
        velocity_fn=lambda state, time: times.append(time) or torch.ones_like(state),
        show_progress=False,
    )

    assert times == [1.0, 0.5]
    torch.testing.assert_close(result, torch.zeros(1))
