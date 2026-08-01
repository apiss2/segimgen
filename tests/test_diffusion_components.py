from types import SimpleNamespace

import torch

import usimgen.core.diffusion as training_module
import usimgen.infer.diffusion as inference_module
from tests.execution_helpers import build_cpu_execution_context
from usimgen.core.diffusion import DiffusionTrainingProcess
from usimgen.infer.diffusion import (
    DiffusionInferenceEngine,
    PreparedSampling,
)


class _FakeInferenceScheduler:
    def __init__(self) -> None:
        self.config = SimpleNamespace(clip_sample=False)
        self.init_noise_sigma = 1.0
        self.timesteps = torch.empty(0)
        self.set_timesteps_calls: list[tuple[int, torch.device | None]] = []
        self.scale_calls: list[torch.Tensor] = []
        self.step_calls: list[torch.Tensor] = []

    def set_timesteps(
        self,
        steps: int,
        device: torch.device | None = None,
    ) -> None:
        self.set_timesteps_calls.append((steps, device))
        self.timesteps = torch.tensor([9, 5, 1], device=device)

    def scale_model_input(
        self,
        state: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        self.scale_calls.append(timestep.detach().clone())
        return state + timestep.to(dtype=state.dtype)

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        state: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> SimpleNamespace:
        del model_output, generator
        self.step_calls.append(timestep.detach().clone())
        return SimpleNamespace(prev_sample=state)


class _CustomPlan:
    def __init__(self) -> None:
        self.prepared_after_set_timesteps = False

    def prepare(
        self,
        *,
        scheduler,
        shape,
        batch,
        execution_context,
    ) -> PreparedSampling:
        del batch
        self.prepared_after_set_timesteps = scheduler.timesteps.tolist() == [9, 5, 1]
        state = torch.zeros(
            tuple(shape),
            device=execution_context.device,
            dtype=torch.float32,
        )
        return PreparedSampling(
            state=state,
            timesteps=scheduler.timesteps[1:],
        )


class _RecordingMethod:
    def __init__(self) -> None:
        self.calls: list[tuple[torch.Tensor, torch.Tensor, object]] = []

    def predict_for_sampling(
        self,
        state: torch.Tensor,
        time_or_step: torch.Tensor,
        batch,
    ) -> torch.Tensor:
        self.calls.append(
            (
                state.detach().clone(),
                time_or_step.detach().clone(),
                batch["condition"],
            )
        )
        return torch.zeros_like(state)


def test_diffusion_inference_uses_scaled_input_and_custom_plan_timesteps(
    monkeypatch,
) -> None:
    scheduler = _FakeInferenceScheduler()
    training_scheduler = object()
    build_calls: list[dict[str, object]] = []

    def _build_scheduler(**kwargs):
        build_calls.append(kwargs)
        return scheduler

    monkeypatch.setattr(inference_module, "build_diffusion_scheduler", _build_scheduler)
    context = build_cpu_execution_context(seed=123)
    engine = DiffusionInferenceEngine(
        method_name="sdm",
        training_scheduler=training_scheduler,
        execution_context=context,
    )
    plan = _CustomPlan()
    method = _RecordingMethod()
    batch = {"condition": ["sample"]}

    result = engine.sample(
        method,
        batch,
        plan=plan,
        shape=(1, 1, 2, 2),
        num_inference_steps=3,
        sampler="ddpm",
        show_progress=False,
    )

    assert build_calls == [
        {
            "sampler": "ddpm",
            "training_scheduler": training_scheduler,
            "solver_order": 2,
        }
    ]
    assert scheduler.set_timesteps_calls == [(3, torch.device("cpu"))]
    assert plan.prepared_after_set_timesteps
    assert [int(call[1].item()) for call in method.calls] == [5, 1]
    assert [int(call.item()) for call in scheduler.scale_calls] == [5, 1]
    assert [int(call.item()) for call in scheduler.step_calls] == [5, 1]
    assert torch.equal(method.calls[0][0], torch.full((1, 1, 2, 2), 5.0))
    assert torch.equal(method.calls[1][0], torch.full((1, 1, 2, 2), 1.0))
    assert all(call[2] is batch["condition"] for call in method.calls)
    assert torch.equal(result, torch.zeros((1, 1, 2, 2)))


def test_diffusion_training_process_preserves_noise_timestep_add_noise_order(
    monkeypatch,
) -> None:
    calls: list[str] = []
    expected_noise = torch.full((2, 3, 4, 4), 0.25)
    expected_timesteps = torch.tensor([3, 7], dtype=torch.long)

    def _randn(*args, **kwargs):
        del args, kwargs
        calls.append("noise")
        return expected_noise

    def _randint(*args, **kwargs):
        del args, kwargs
        calls.append("timestep")
        return expected_timesteps

    class _TrainingScheduler:
        config = SimpleNamespace(num_train_timesteps=10)

        def add_noise(self, clean_state, noise, timesteps):
            calls.append("add_noise")
            assert noise is expected_noise
            assert timesteps is expected_timesteps
            return clean_state + noise

    monkeypatch.setattr(training_module.torch, "randn", _randn)
    monkeypatch.setattr(training_module.torch, "randint", _randint)
    clean_state = torch.ones((2, 3, 4, 4))
    process = DiffusionTrainingProcess(
        scheduler=_TrainingScheduler(),
        execution_context=build_cpu_execution_context(seed=123),
    )

    sample = process.prepare(clean_state)

    assert calls == ["noise", "timestep", "add_noise"]
    assert sample.target_noise is expected_noise
    assert sample.timesteps is expected_timesteps
    assert torch.equal(sample.noisy_state, clean_state + expected_noise)
