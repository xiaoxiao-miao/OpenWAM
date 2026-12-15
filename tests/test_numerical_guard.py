from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import torch
from torch import nn

import os

from open_wam.training.numerical_guard import (
    BackwardProbe,
    configure_sdpa_backend,
    tensor_report,
)
from open_wam.training.runtime import TrainingRuntime
from open_wam.training.state import TrainState
from open_wam.training.strategies import _clip_grad_norm_mixed, global_grad_norm


def test_backward_probe_names_the_module_that_creates_a_nonfinite_gradient() -> None:
    class _NanBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden: torch.Tensor) -> torch.Tensor:
            return hidden

        @staticmethod
        def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
            return torch.full_like(grad, float("nan"))

    class NanLinear(nn.Linear):
        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            return _NanBackward.apply(super().forward(hidden))

    model = nn.Sequential(NanLinear(2, 1))
    probe = BackwardProbe()
    probe.install(model)
    loss = model(torch.ones(1, 2, requires_grad=True)).sum()
    assert bool(torch.isfinite(loss).all())
    loss.backward()

    report = probe.report()
    assert report["creator"] == "0"
    assert report["first_nonfinite_grad_output"] is None
    assert report["first_nonfinite_param"] in {"0.weight", "0.bias"}
    assert report["param_hook_calls"] >= 1


def test_backward_probe_names_a_parameter_when_activation_grads_stay_finite() -> None:
    class _NanWeight(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(hidden)
            ctx.weight_shape = weight.shape
            return hidden @ weight

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            (hidden,) = ctx.saved_tensors
            return torch.ones_like(hidden), torch.full(ctx.weight_shape, float("nan"))

    class NanWeight(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(2, 1))

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            return _NanWeight.apply(hidden, self.weight)

    model = NanWeight()
    probe = BackwardProbe()
    probe.install(model)
    loss = model(torch.ones(1, 2)).sum()
    assert bool(torch.isfinite(loss).all())
    loss.backward()

    report = probe.report()
    assert report["creator"] is None
    assert report["first_nonfinite_param"] == "weight"
    assert report["module_hooks_installed"] == 0
    assert report["param_hooks_installed"] == 1


def test_sdpa_backend_stays_on_the_default_path_without_the_env() -> None:
    previous = os.environ.pop("OPEN_WAM_SDPA_MATH", None)
    try:
        assert configure_sdpa_backend() == {"math_only": False}
    finally:
        if previous is not None:
            os.environ["OPEN_WAM_SDPA_MATH"] = previous


def test_tensor_report_marks_nonfinite_values() -> None:
    report = tensor_report(torch.tensor([1.0, float("nan"), 3.0]))

    assert report["finite"] is False
    assert report["nonfinite_count"] == 1
    assert report["min"] == 1.0
    assert report["max"] == 3.0


def test_global_grad_norm_does_not_change_gradients() -> None:
    parameter = nn.Parameter(torch.ones(2, 2))
    parameter.grad = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    original = parameter.grad.clone()

    norm = global_grad_norm([parameter], distributed=False)

    assert torch.equal(parameter.grad, original)
    assert float(norm) == 5.0


def test_clip_scales_only_when_norm_exceeds_the_limit() -> None:
    parameter = nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([3.0, 4.0])

    norm = _clip_grad_norm_mixed([parameter], 2.5, distributed=False)

    assert float(norm) == 5.0
    assert torch.allclose(parameter.grad, torch.tensor([1.5, 2.0]))


def _runtime(tmp_path, model, forward, optimizer, strategy_step):
    runtime = TrainingRuntime.__new__(TrainingRuntime)
    runtime.step_executor = SimpleNamespace(
        batch_adapter=SimpleNamespace(move_to_device=lambda batch, device: batch),
        forward_train=forward,
    )
    runtime.strategy = SimpleNamespace(
        device=torch.device("cpu"),
        rank=0,
        distributed=False,
        set_gradient_sync=lambda model, *, enabled: None,
        autocast_context=nullcontext,
        backward=lambda loss: loss.backward(),
        unscale_=lambda optimizer_arg: None,
        optimizer_step=strategy_step,
        zero_grad=lambda optimizer_arg: optimizer_arg.zero_grad(),
    )
    runtime.optimizer = optimizer
    runtime.scheduler = SimpleNamespace(step=lambda: None, get_last_lr=lambda: [1e-5])
    runtime.model = model
    runtime.train_state = TrainState(run_name="numerical-guard")
    runtime.config = SimpleNamespace(
        training=SimpleNamespace(gradient_accumulation_steps=1, max_grad_norm=None),
        trainer=SimpleNamespace(log_every_n_steps=1, save_interval=None),
    )
    runtime.log_sink = SimpleNamespace(
        log_metrics=lambda **kwargs: None,
        log_event=lambda **kwargs: None,
    )
    runtime._accumulated_train_metrics = {}
    runtime.numerical_guard_dir = tmp_path
    return runtime


def test_guard_stops_before_optimizer_step_when_loss_is_nan(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPEN_WAM_NUMERICAL_GUARD", "1")
    stepped = False

    def optimizer_step(optimizer_arg) -> None:
        nonlocal stepped
        del optimizer_arg
        stepped = True

    model = nn.Linear(2, 1, bias=False)
    runtime = _runtime(
        tmp_path,
        model,
        lambda batch: SimpleNamespace(
            loss=torch.tensor(float("nan"), requires_grad=True),
            metrics={},
            output=None,
            numerical_diagnostics={"dropped": [False], "any_dropped": False},
        ),
        torch.optim.AdamW(model.parameters(), lr=1e-5),
        optimizer_step,
    )

    try:
        runtime._train_micro_step(batch=SimpleNamespace(metadata=()))
    except RuntimeError as exc:
        assert "loss" in str(exc)
    else:
        raise AssertionError("NaN loss must abort the micro-step.")

    assert stepped is False
    assert runtime.train_state.optimizer_step == 0


def test_guard_keeps_an_unclipped_finite_update(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPEN_WAM_NUMERICAL_GUARD", "1")
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[3.0, 4.0]]))
    observed = {}

    def forward(batch):
        del batch
        return SimpleNamespace(
            loss=model.weight.square().sum(),
            metrics={},
            output=None,
            numerical_diagnostics={"dropped": [False], "any_dropped": False},
        )

    def optimizer_step(optimizer_arg) -> None:
        observed["grad"] = model.weight.grad.detach().clone()
        optimizer_arg.step()

    runtime = _runtime(
        tmp_path,
        model,
        forward,
        torch.optim.AdamW(model.parameters(), lr=1e-5),
        optimizer_step,
    )
    runtime._train_micro_step(batch=SimpleNamespace(metadata=()))

    assert torch.equal(observed["grad"], torch.tensor([[6.0, 8.0]]))
    assert runtime.train_state.optimizer_step == 1
