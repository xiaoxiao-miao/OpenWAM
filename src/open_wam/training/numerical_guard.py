"""Fail-fast numerical checks that do not change the optimization step.

The guard is off unless ``OPEN_WAM_NUMERICAL_GUARD=1``. While it is off, training
uses the original update path. While it is on, every rank records micro-step
context and stops the whole job before an optimizer update if any rank sees a
non-finite value. A bad update that has already been applied also stops the
job, before a checkpoint can be written.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from open_wam.training.strategies import _local_grad_tensor, global_grad_norm

GUARD_ENV = "OPEN_WAM_NUMERICAL_GUARD"
SDPA_MATH_ENV = "OPEN_WAM_SDPA_MATH"
BACKWARD_PROBE_ENV = "OPEN_WAM_BACKWARD_PROBE"
_SAMPLE_KEYS = (
    "episode_index",
    "clip_id",
    "observation_start",
    "observed_prefix_frames",
    "future_suffix_frames",
    "valid_video_frames",
    "padded_video_frames",
    "stream_keys",
    "latent_shape",
    "tasks",
)


def numerical_guard_enabled() -> bool:
    return os.getenv(GUARD_ENV, "0") == "1"


def text_dropout_diagnostics(prepared) -> dict[str, Any] | None:
    """Record which rows replaced their text conditioning.

    The dropout draw itself stays in the existing executor. This only reads the
    tensors that draw already produced.
    """

    if not numerical_guard_enabled():
        return None
    policy_batch = prepared.policy_batch
    text = prepared.text_context
    source = getattr(policy_batch, "source_text_context", None)
    if isinstance(text, torch.Tensor) and isinstance(source, torch.Tensor):
        dropped = [
            not torch.equal(text[index].detach(), source[index].detach())
            for index in range(int(text.shape[0]))
        ]
        return {"dropped": dropped, "any_dropped": any(dropped)}
    extra = getattr(policy_batch, "extra", {}) or {}
    source_text = extra.get("source_task_text")
    task_text = extra.get("task_text")
    if isinstance(source_text, tuple) and isinstance(task_text, tuple):
        dropped = [
            original not in (None, "") and current == ""
            for original, current in zip(source_text, task_text, strict=True)
        ]
        return {"dropped": dropped, "any_dropped": any(dropped)}
    batch_size = int(policy_batch.actions.shape[0]) if policy_batch.actions is not None else 0
    return {"dropped": [False] * batch_size, "any_dropped": False}


def tensor_report(value: torch.Tensor | None) -> dict[str, Any]:
    if not isinstance(value, torch.Tensor):
        return {"present": False}
    local = _local_grad_tensor(value.detach())
    finite = torch.isfinite(local) if local.numel() else torch.ones((), dtype=torch.bool)
    all_finite = bool(finite.all().item()) if local.numel() else True
    report: dict[str, Any] = {
        "present": True,
        "shape": [int(dim) for dim in local.shape],
        "dtype": str(local.dtype).removeprefix("torch."),
        "numel": int(local.numel()),
        "finite": all_finite,
        "nonfinite_count": int((~finite).sum().item()) if local.numel() else 0,
    }
    if local.numel() == 0:
        return report
    finite_values = local.float() if all_finite else local.float()[finite]
    if finite_values.numel() == 0:
        return report
    report.update(
        {
            "min": float(finite_values.min().item()),
            "max": float(finite_values.max().item()),
            "mean": float(finite_values.mean().item()),
            "std": float(finite_values.std(unbiased=False).item()),
            "rms": float(torch.sqrt(finite_values.square().mean()).item()),
        }
    )
    return report


def json_ready(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            item = value.detach().float().cpu().item()
            return item if item == item else None
        return tensor_report(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, float) and value != value:
        return None
    return value


def sample_records(batch) -> list[dict[str, Any]]:
    metadata = getattr(batch, "metadata", None)
    if not isinstance(metadata, (tuple, list)):
        return []
    records = []
    for sample in metadata:
        if not isinstance(sample, dict):
            records.append({})
            continue
        records.append({key: json_ready(sample.get(key)) for key in _SAMPLE_KEYS if key in sample})
    return records


def layout_records(layouts) -> list[dict[str, Any]]:
    records = []
    for layout in layouts or ():
        if layout is None:
            continue
        record = {}
        for key in (
            "observed_frames",
            "future_frames",
            "total_frames",
            "chunk_size",
            "window_size",
        ):
            if hasattr(layout, key):
                record[key] = int(getattr(layout, key))
        if record:
            records.append(record)
    return records


def loss_mask_count(mask: torch.Tensor | None) -> int | None:
    if not isinstance(mask, torch.Tensor):
        return None
    return int(mask.detach().float().sum().item())


class TransformerLayerProbe:
    """Remember the first shared transformer block whose output is non-finite."""

    def __init__(self) -> None:
        self.first_nonfinite_layer: str | None = None
        self._handles: list[Any] = []

    def install(self, model) -> None:
        if self._handles:
            return
        named = getattr(model, "named_modules", None)
        if not callable(named):
            return
        from open_wam.models.visual_tower.shared_transformer_support import (
            SharedTransformerBlock,
        )

        for name, module in named():
            if isinstance(module, SharedTransformerBlock):
                self._handles.append(
                    module.register_forward_hook(self._make_hook(name))
                )

    def reset(self) -> None:
        self.first_nonfinite_layer = None

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output) -> None:
            if self.first_nonfinite_layer is not None:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            if isinstance(hidden, torch.Tensor) and hidden.numel():
                if not bool(torch.isfinite(hidden).all().item()):
                    self.first_nonfinite_layer = name

        return hook


def backward_probe_enabled() -> bool:
    return os.environ.get(BACKWARD_PROBE_ENV, "0") == "1"


def _tree_nonfinite(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return value.numel() > 0 and not bool(torch.isfinite(value).all().item())
    if isinstance(value, (tuple, list)):
        return any(_tree_nonfinite(item) for item in value)
    return False


class BackwardProbe:
    """Name the first module or parameter whose backward is non-finite.

    Module hooks run from the loss toward the inputs. ``creator`` is the first
    module whose incoming activation gradient is finite and whose gradient
    toward the inputs is not. ``first_nonfinite_grad_output`` is the first
    module that already receives a non-finite gradient from downstream.

    Parameter hooks see the gradient after it is accumulated onto the
    parameter. That still runs when activation checkpointing skips module
    hooks. ``first_nonfinite_param`` is the first such parameter in backward
    order.
    """

    def __init__(self) -> None:
        self.creator: str | None = None
        self.first_nonfinite_grad_output: str | None = None
        self.first_nonfinite_param: str | None = None
        self.nonfinite_params: list[str] = []
        self.module_hooks_installed = 0
        self.param_hooks_installed = 0
        self.module_hook_calls = 0
        self.param_hook_calls = 0
        self._handles: list[Any] = []

    def install(self, model) -> None:
        if self._handles:
            return
        named = getattr(model, "named_modules", None)
        if callable(named):
            for name, module in named():
                class_name = type(module).__name__
                if not any(
                    token in class_name
                    for token in ("Attention", "Norm", "Embed", "Linear", "Block")
                ):
                    continue
                self._handles.append(module.register_full_backward_hook(self._make_hook(name)))
        self.module_hooks_installed = len(self._handles)
        named_parameters = getattr(model, "named_parameters", None)
        if not callable(named_parameters):
            return
        for name, param in named_parameters():
            register = getattr(param, "register_post_accumulate_grad_hook", None)
            if not callable(register):
                continue
            self._handles.append(register(self._make_param_hook(name)))
            self.param_hooks_installed += 1

    def reset(self) -> None:
        self.creator = None
        self.first_nonfinite_grad_output = None
        self.first_nonfinite_param = None
        self.nonfinite_params = []
        self.module_hook_calls = 0
        self.param_hook_calls = 0

    def report(self) -> dict[str, Any]:
        return {
            "creator": self.creator,
            "first_nonfinite_grad_output": self.first_nonfinite_grad_output,
            "first_nonfinite_param": self.first_nonfinite_param,
            "nonfinite_params": list(self.nonfinite_params),
            "module_hooks_installed": self.module_hooks_installed,
            "param_hooks_installed": self.param_hooks_installed,
            "module_hook_calls": self.module_hook_calls,
            "param_hook_calls": self.param_hook_calls,
        }

    def _make_hook(self, name: str):
        def hook(_module, grad_input, grad_output) -> None:
            self.module_hook_calls += 1
            output_bad = _tree_nonfinite(grad_output)
            input_bad = _tree_nonfinite(grad_input)
            if output_bad and self.first_nonfinite_grad_output is None:
                self.first_nonfinite_grad_output = name
            if input_bad and not output_bad and self.creator is None:
                self.creator = name

        return hook

    def _make_param_hook(self, name: str):
        def hook(param: torch.Tensor) -> None:
            self.param_hook_calls += 1
            if len(self.nonfinite_params) >= 8:
                return
            grad = getattr(param, "grad", None)
            if not isinstance(grad, torch.Tensor):
                return
            local = _local_grad_tensor(grad)
            if local.numel() == 0 or bool(torch.isfinite(local).all().item()):
                return
            self.nonfinite_params.append(name)
            if self.first_nonfinite_param is None:
                self.first_nonfinite_param = name

        return hook


def rank_flags(local_bad: bool, device: torch.device) -> list[int]:
    """Gather one failure bit from every rank. Every rank must call this."""

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return [1 if local_bad else 0]
    tensor = torch.tensor(
        [1 if local_bad else 0],
        device=device if device.type == "cuda" else "cpu",
        dtype=torch.int32,
    )
    if dist.get_backend() == "nccl" and tensor.device.type != "cuda":
        tensor = tensor.to(device=torch.device("cuda", torch.cuda.current_device()))
    gathered = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    return [int(item.item()) for item in gathered]


def summarize_gradients(parameters, *, distributed: bool) -> dict[str, Any]:
    nonfinite_names: list[str] = []
    nonfinite_count = 0
    named = getattr(parameters, "named_parameters", None)
    pairs = named() if callable(named) else ()
    for name, param in pairs:
        grad = getattr(param, "grad", None)
        if grad is None:
            continue
        local = _local_grad_tensor(grad).detach()
        if local.numel() == 0 or bool(torch.isfinite(local).all().item()):
            continue
        nonfinite_count += int((~torch.isfinite(local)).sum().item())
        if len(nonfinite_names) < 20:
            nonfinite_names.append(name)
    norm = global_grad_norm(_parameter_list(parameters), distributed=distributed)
    return {
        "grad_norm_before_clip": _finite_float(norm),
        "nonfinite_grad_count": nonfinite_count,
        "nonfinite_grad_names": nonfinite_names,
        "grad_finite": nonfinite_count == 0 and _finite_float(norm) is not None,
    }


def _parameter_list(parameters):
    if hasattr(parameters, "parameters") and callable(parameters.parameters):
        return list(parameters.parameters())
    return list(parameters)


def parameter_snapshot(model) -> list[torch.Tensor | None]:
    snapshots: list[torch.Tensor | None] = []
    named = getattr(model, "parameters", None)
    if not callable(named):
        return snapshots
    for param in model.parameters():
        if not getattr(param, "requires_grad", False):
            snapshots.append(None)
            continue
        if not isinstance(param, torch.Tensor) or not param.is_floating_point():
            snapshots.append(None)
            continue
        snapshots.append(_local_grad_tensor(param.detach()).detach().to("cpu"))
    return snapshots


def relative_parameter_update(model, snapshots: list[torch.Tensor | None], *, distributed: bool) -> dict[str, Any]:
    delta_sq = torch.zeros((), dtype=torch.float32)
    base_sq = torch.zeros((), dtype=torch.float32)
    nonfinite = 0
    parameters = list(model.parameters()) if hasattr(model, "parameters") else []
    for param, previous in zip(parameters, snapshots, strict=False):
        if previous is None:
            continue
        local = _local_grad_tensor(param.detach()).detach().float().cpu()
        if local.shape != previous.shape:
            continue
        finite = torch.isfinite(local)
        if not bool(finite.all().item()):
            nonfinite += int((~finite).sum().item())
        delta = local - previous.float()
        delta_sq = delta_sq + delta.square().sum()
        base_sq = base_sq + previous.float().square().sum()
    if distributed and dist.is_initialized():
        delta_sq = delta_sq.to(device=_reduction_device())
        base_sq = base_sq.to(device=delta_sq.device)
        dist.all_reduce(delta_sq, op=dist.ReduceOp.SUM)
        dist.all_reduce(base_sq, op=dist.ReduceOp.SUM)
    delta_norm = torch.sqrt(delta_sq)
    base_norm = torch.sqrt(base_sq)
    relative = delta_norm / (base_norm + 1e-12)
    return {
        "parameter_norm": _finite_float(base_norm),
        "parameter_delta_norm": _finite_float(delta_norm),
        "relative_parameter_update": _finite_float(relative),
        "nonfinite_parameter_count": nonfinite,
        "parameters_finite": nonfinite == 0 and _finite_float(base_norm) is not None,
    }


def optimizer_state_report(optimizer) -> dict[str, Any]:
    nonfinite = 0
    moment_max = 0.0
    moment_tensors = 0
    state = getattr(optimizer, "state", {})
    for slot in state.values():
        if not isinstance(slot, dict):
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            value = slot.get(key)
            if not isinstance(value, torch.Tensor) or value.numel() == 0:
                continue
            moment_tensors += 1
            local = _local_grad_tensor(value.detach())
            finite = torch.isfinite(local)
            if not bool(finite.all().item()):
                nonfinite += int((~finite).sum().item())
            if bool(finite.any().item()):
                moment_max = max(moment_max, float(local.float()[finite].abs().max().item()))
    return {
        "moment_tensors": moment_tensors,
        "nonfinite_moment_count": nonfinite,
        "moment_max_abs": moment_max,
        "optimizer_state_finite": nonfinite == 0,
    }


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_ready(record), default=str) + "\n")


def save_failure_tensors(directory: Path, payload: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {
        key: value.detach().to("cpu")
        for key, value in payload.items()
        if isinstance(value, torch.Tensor)
    }
    metadata = {key: json_ready(value) for key, value in payload.items() if key not in tensors}
    if tensors:
        torch.save(tensors, directory / "tensors.pt")
    (directory / "record.json").write_text(
        json.dumps(metadata, indent=2, default=str),
        encoding="utf-8",
    )


def guard_directory(runtime) -> Path:
    configured = getattr(runtime, "numerical_guard_dir", None)
    if configured is not None:
        return Path(configured)
    from open_wam.training.runtime import resolve_runtime_output_dir

    return resolve_runtime_output_dir(runtime.config) / "numerical_guard"


def configure_sdpa_backend() -> dict[str, bool]:
    """Force math SDPA when ``OPEN_WAM_SDPA_MATH=1``.

    Math mode disables flash, memory-efficient, and cuDNN kernels. cuDNN must
    be disabled too: with only flash and memory-efficient off, the dispatcher
    still selects the cuDNN kernel whose backward is non-finite on the captured
    query.
    """

    requested = os.environ.get(SDPA_MATH_ENV, "0") == "1"
    if not requested or not torch.cuda.is_available():
        return {"math_only": False}
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    return {
        "math_only": True,
        "flash_sdp": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient_sdp": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        "cudnn_sdp": bool(torch.backends.cuda.cudnn_sdp_enabled()),
        "math_sdp": bool(torch.backends.cuda.math_sdp_enabled()),
    }


def startup_record() -> dict[str, Any]:
    return {
        "enabled": True,
        "torch_initial_seed": int(torch.initial_seed()),
        "sample_order": "not_aligned_to_failed_run",
        "sample_order_reason": (
            "The failed run did not checkpoint dataloader workers or CUDA RNG. "
            "This process starts from the same weights and config, and the "
            "sampled batch order can differ."
        ),
    }


def _reduction_device() -> torch.device:
    if dist.is_initialized() and dist.get_backend() == "nccl" and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _finite_float(value: torch.Tensor) -> float | None:
    item = float(value.detach().float().cpu().item())
    if item != item or item in (float("inf"), float("-inf")):
        return None
    return item
