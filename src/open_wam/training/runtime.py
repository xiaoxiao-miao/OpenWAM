from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from open_wam.configs import (
    AuxiliaryValidationTaskConfig,
    BatchingMode,
    CheckpointMode,
    ExperimentConfig,
    LoopPolicyName,
    resolve_experiment_config,
    validate_experiment_config_runtime_contract,
)
from open_wam.data.artifacts import DatasetArtifactStatus
from open_wam.pipelines import build_variant_pipeline_from_config

from .auxiliary_validation import (
    AuxiliaryValidationDataset,
    AuxiliaryValidationRun,
    _auxiliary_validation_summary_metrics,
    _resolve_auxiliary_validation_source,
    build_auxiliary_validation_runs,
)
from .checkpoint_export import resolve_runtime_backbone_export_keys
from .checkpoints import CheckpointManager
from .controls import TrainabilityReport, apply_training_component_controls
from .data_loading import (
    _uses_dynamics_routing,
    _validate_dynamics_source_sampling,
    build_runtime_dataloaders,
    preflight_runtime_dataset_artifacts,
)
from .launch import DistributedLaunchContext, validate_training_launch
from .logging import (
    CompositeLogSink,
    ConsoleLogSink,
    JsonlLogSink,
    NoopLogSink,
    WandBLogSink,
    build_log_sink,
)
from .loop_policies import EpochLoopPolicy, StepLoopPolicy
from .optim import (
    _is_floating_dtype,
    _normalize_optimizer_state_dtypes,
    _optimizer_state_target_dtype,
    build_optimizer,
    build_scheduler,
)
from .state import TrainState
from .step_executor import PipelineTrainStepExecutor, build_batch_adapter
from .strategies import build_training_strategy

# Keep historical runtime-module lookups stable while canonical owners remain
# role-specific. These names are compatibility aliases, not extension points.
_RUNTIME_COMPATIBILITY_EXPORTS = (
    AuxiliaryValidationDataset,
    ConsoleLogSink,
    JsonlLogSink,
    NoopLogSink,
    WandBLogSink,
    _is_floating_dtype,
    _optimizer_state_target_dtype,
    _resolve_auxiliary_validation_source,
    _uses_dynamics_routing,
    _validate_dynamics_source_sampling,
)


def _local_tensor_view(tensor: torch.Tensor) -> torch.Tensor:
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        DTensor = None
    if DTensor is not None and isinstance(tensor, DTensor):
        return tensor.to_local()
    return tensor


def _checkpointing_requested(config: ExperimentConfig) -> bool:
    trainer_config = config.trainer
    return bool(
        trainer_config.enable_checkpointing
        or (
            trainer_config.save_interval is not None
            and trainer_config.save_interval > 0
        )
    )


def _validation_metric_weight(batch: object) -> int:
    """Keep legacy batch means, but count original samples in variable batches.

    The variable-length pipeline returns an equal-weight mean of per-sample
    decoder outputs. Weight that mean by its sample count so a short final
    validation batch does not receive the same weight as a full batch.
    """

    mode = BatchingMode(getattr(batch, "batching_mode", BatchingMode.STRICT))
    if mode is BatchingMode.STRICT:
        return 1
    lengths = getattr(batch, "sequence_lengths", ())
    if not lengths or any(int(length) <= 0 for length in lengths):
        raise ValueError(
            "Variable-length validation requires positive sequence_lengths."
        )
    actions = getattr(batch, "actions", None)
    if (
        not isinstance(actions, torch.Tensor)
        or int(actions.shape[0]) != len(lengths)
    ):
        raise ValueError(
            "Validation sequence_lengths must match the original sample batch size."
        )
    return len(lengths)


class TrainingRuntime:
    """Composable training runtime built from general, decoupled components."""

    def __init__(
        self,
        *,
        config: ExperimentConfig,
        model: torch.nn.Module,
        strategy,
        train_loader: DataLoader,
        val_loader: DataLoader,
        step_executor: PipelineTrainStepExecutor,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        checkpoint_manager: CheckpointManager,
        log_sink: CompositeLogSink,
        train_state: TrainState,
        trainability_report: TrainabilityReport,
        dynamics_metric_namespace: str | None = None,
        dataset_artifacts: tuple[DatasetArtifactStatus, ...] = (),
        auxiliary_validation_runs: tuple[AuxiliaryValidationRun, ...] = (),
    ) -> None:
        self.config = config
        self.model = model
        self.strategy = strategy
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.step_executor = step_executor
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.checkpoint_manager = checkpoint_manager
        self.log_sink = log_sink
        self.train_state = train_state
        self.trainability_report = trainability_report
        self.dynamics_metric_namespace = dynamics_metric_namespace
        self.dataset_artifacts = dataset_artifacts
        self.auxiliary_validation_runs = auxiliary_validation_runs
        self._last_validation_optimizer_step: int | None = None
        self._accumulated_train_metrics: dict[str, list[torch.Tensor]] = {}

    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig,
        *,
        launch_context: DistributedLaunchContext | None = None,
    ) -> TrainingRuntime:
        config = validate_experiment_config_runtime_contract(
            resolve_experiment_config(config)
        )
        resolved_launch_context = launch_context or DistributedLaunchContext.from_env()
        validate_training_launch(config.trainer, resolved_launch_context)
        dataset_artifacts = preflight_runtime_dataset_artifacts(config)
        strategy = build_training_strategy(
            config.trainer,
            launch_context=resolved_launch_context,
        )
        model = build_variant_pipeline_from_config(config)
        visual_tower = getattr(model, "visual_tower", None)
        policy_variant = getattr(model, "policy_variant", None)
        action_dim = getattr(visual_tower, "action_dim", None)
        if visual_tower is not None and action_dim is not None:
            # Initialize reference runtime weights before FSDP/DDP wrapping so
            # shared-core state dict keys stay in the replica module namespace.
            visual_tower.get_runtime_backbone(action_dim=action_dim)
        if visual_tower is not None and policy_variant is not None:
            # Variant-owned warm starts must happen before strategy wrapping so
            # replicated modules all inherit the same initialized weights.
            policy_variant.initialize_for_training(visual_tower)
        runtime_backbone_export_keys = None
        if config.trainer.export_runtime_backbone:
            if visual_tower is None or action_dim is None:
                raise ValueError(
                    "Runtime-backbone export requires an initialized visual tower."
                )
            runtime_backbone_export_keys = resolve_runtime_backbone_export_keys(
                backbone=visual_tower.get_runtime_backbone(action_dim=int(action_dim)),
                topology=model.module_topology(),
                selectors=config.trainer.runtime_backbone_export_components,
            )
        trainability_report = apply_training_component_controls(model, config.training)
        dynamics_metric_namespace = model.action_decoder.dynamics_metric_namespace
        # Load video-pretrain weights before FSDP shards the parameters, then
        # interpolate the action expert from those loaded video blocks.
        initialization_checkpoint = None
        if config.trainer.initialize_weights_from is not None:
            output_dir = resolve_runtime_output_dir(config)
            checkpoint_root = (
                Path(config.trainer.checkpoint_dir)
                if config.trainer.checkpoint_dir
                else output_dir / "checkpoints"
            )
            initialization_manager = CheckpointManager(
                root_dir=checkpoint_root,
                config=config,
                checkpoint_mode=config.trainer.checkpoint_mode,
                max_checkpoints_to_keep=config.trainer.max_checkpoints_to_keep,
                export_runtime_backbone=config.trainer.export_runtime_backbone,
                runtime_backbone_export_keys=runtime_backbone_export_keys,
            )
            initialization_checkpoint = initialization_manager.initialize_weights(
                path=config.trainer.initialize_weights_from,
                model=model,
                map_location="cpu",
            )
            reinitialize_action_expert = getattr(
                policy_variant,
                "reinitialize_action_expert_from_video",
                None,
            )
            if visual_tower is not None and callable(reinitialize_action_expert):
                reinitialize_action_expert(visual_tower)
        model = strategy.prepare_model(model)
        batch_adapter = build_batch_adapter(config.trainer.batch_adapter)
        step_executor = PipelineTrainStepExecutor(
            pipeline=model,
            batch_adapter=batch_adapter,
            training_config=config.training,
        )
        train_loader, val_loader = build_runtime_dataloaders(config, strategy)
        auxiliary_validation_runs = build_auxiliary_validation_runs(
            config,
            strategy,
            train_loader=train_loader,
            val_loader=val_loader,
        )
        optimizer = build_optimizer(model, config.training)
        scheduler = build_scheduler(optimizer, config.training)
        output_dir = resolve_runtime_output_dir(config)
        checkpoint_root = (
            Path(config.trainer.checkpoint_dir)
            if config.trainer.checkpoint_dir
            else output_dir / "checkpoints"
        )
        checkpoint_manager = CheckpointManager(
            root_dir=checkpoint_root,
            config=config,
            checkpoint_mode=config.trainer.checkpoint_mode,
            max_checkpoints_to_keep=config.trainer.max_checkpoints_to_keep,
            export_runtime_backbone=config.trainer.export_runtime_backbone,
            runtime_backbone_export_keys=runtime_backbone_export_keys,
        )
        run_name = config.trainer.run_name or config.name
        train_state = TrainState(run_name=run_name)
        log_sink = build_log_sink(
            config=config, output_dir=output_dir, run_name=run_name, strategy=strategy
        )
        runtime = cls(
            config=config,
            model=model,
            strategy=strategy,
            train_loader=train_loader,
            val_loader=val_loader,
            step_executor=step_executor,
            optimizer=optimizer,
            scheduler=scheduler,
            checkpoint_manager=checkpoint_manager,
            log_sink=log_sink,
            train_state=train_state,
            trainability_report=trainability_report,
            dynamics_metric_namespace=dynamics_metric_namespace,
            dataset_artifacts=dataset_artifacts,
            auxiliary_validation_runs=auxiliary_validation_runs,
        )
        if initialization_checkpoint is not None:
            runtime.log_sink.log_event(
                name="initialize_weights",
                payload={"resolved_checkpoint_path": str(initialization_checkpoint)},
            )
        elif config.trainer.initialize_weights_from is not None:
            runtime.initialize_weights(config.trainer.initialize_weights_from)
        if config.trainer.resume_from is not None:
            runtime.resume(config.trainer.resume_from)
        return runtime

    def initialize_weights(self, checkpoint_path: str) -> None:
        resolved_path = self.checkpoint_manager.initialize_weights(
            path=checkpoint_path,
            model=self.strategy.unwrap_model(self.model),
            map_location="cpu",
        )
        self.log_sink.log_event(
            name="initialize_weights",
            payload={"resolved_checkpoint_path": str(resolved_path)},
        )

    def resume(self, checkpoint_path: str) -> None:
        self._require_sized_train_loader(operation="Full-state resume")
        current_run_name = self.train_state.run_name
        train_state, payload = self.checkpoint_manager.load(
            path=checkpoint_path,
            model=self.strategy.unwrap_model(self.model),
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            map_location="cpu",
        )
        _normalize_optimizer_state_dtypes(self.optimizer)
        if train_state.run_name is None:
            train_state.run_name = current_run_name
        self.train_state = train_state
        self.strategy.load_state_dict(
            payload.get("strategy_state_dict") if isinstance(payload, dict) else None
        )
        self.log_sink.log_event(
            name="resume",
            payload={
                "checkpoint_path": checkpoint_path,
                "resolved_checkpoint_path": self.train_state.resume_source,
                "optimizer_step": self.train_state.optimizer_step,
            },
        )

    def run(self) -> TrainState:
        if (
            _checkpointing_requested(self.config)
            and self.config.trainer.checkpoint_mode
            == CheckpointMode.FULL_TRAINING_STATE
        ):
            self._require_sized_train_loader(operation="Full-state checkpointing")
        self.log_sink.log_event(
            name="run_start",
            payload={
                "run_name": self.train_state.run_name,
                "runtime": self.config.trainer.runtime,
                "batch_adapter": self.config.trainer.batch_adapter,
                "loop_policy": self.config.trainer.loop_policy,
                "strategy": self.config.trainer.strategy,
                "launch": self.strategy.launch_context.to_dict(),
                "dataset_artifacts": [
                    status.to_dict() for status in self.dataset_artifacts
                ],
                "output_dir": str(resolve_runtime_output_dir(self.config)),
                "enabled_objectives": self.trainability_report.enabled_objectives,
                "trainable_components": self.trainability_report.trainable_components,
                "frozen_components": self.trainability_report.frozen_components,
                "validation_interval": self.config.trainer.validation_interval,
                "auxiliary_validation_tasks": [
                    {
                        "name": run.config.name,
                        "phase": run.config.phase,
                        "dataset_split": run.config.dataset_split.value,
                        "source": run.config.source.value,
                        "resolved_source": run.resolved_source,
                        "mode_override": (
                            None
                            if run.config.mode_override is None
                            else run.config.mode_override.value
                        ),
                        "max_batches": run.config.max_batches,
                    }
                    for run in self.auxiliary_validation_runs
                ],
                "trainable_parameters": self.trainability_report.trainable_parameters,
                "total_parameters": self.trainability_report.total_parameters,
            },
        )
        self.strategy.zero_grad(self.optimizer)
        try:
            if self.config.trainer.loop_policy == LoopPolicyName.STEPS:
                max_steps = self.config.training.num_steps
                if max_steps is None:
                    raise ValueError(
                        "`training.num_steps` is required when `trainer.loop_policy = steps`."
                    )
                self._run_step_loop(
                    StepLoopPolicy(
                        max_steps=max_steps,
                        limit_train_batches=self.config.trainer.limit_train_batches,
                        limit_val_batches=self.config.trainer.limit_val_batches,
                    )
                )
            else:
                self._run_epoch_loop(
                    EpochLoopPolicy(
                        max_epochs=self.config.trainer.max_epochs,
                        limit_train_batches=self.config.trainer.limit_train_batches,
                        limit_val_batches=self.config.trainer.limit_val_batches,
                    )
                )
        finally:
            self.log_sink.close()
            self.strategy.close()
        return self.train_state

    def _run_epoch_loop(self, policy: EpochLoopPolicy) -> None:
        while policy.should_continue(self.train_state):
            _set_sampler_epoch(self.train_loader, self.train_state.epoch_index)
            loader_pass_batches = self._train_loader_pass_batches(
                limit_train_batches=policy.limit_train_batches
            )
            resume_batch_idx = self._next_train_batch_index(
                loader_pass_batches=loader_pass_batches
            )
            loader_pass_complete = False
            if resume_batch_idx > 0 and self.strategy.is_main_process:
                self.log_sink.log_event(
                    name="resume_epoch_cursor",
                    payload={
                        "epoch_index": self.train_state.epoch_index,
                        "skip_batches": resume_batch_idx,
                        "seen_batches": self.train_state.seen_batches,
                    },
                )
            for batch_idx, batch in enumerate(self.train_loader):
                if batch_idx < resume_batch_idx:
                    continue
                if (
                    policy.limit_train_batches is not None
                    and batch_idx >= policy.limit_train_batches
                ):
                    break
                previous_optimizer_step = self.train_state.optimizer_step
                self._train_micro_step(batch)
                loader_pass_complete = (
                    self._record_next_batch_cursor(
                        batch_idx=batch_idx,
                        loader_pass_batches=loader_pass_batches,
                    )
                    or loader_pass_complete
                )
                if self._should_run_validation_interval(
                    previous_optimizer_step=previous_optimizer_step
                ):
                    self._run_all_validation(limit_batches=policy.limit_val_batches)
                if (
                    self.train_state.optimizer_step != previous_optimizer_step
                    and self._should_save_checkpoint()
                ):
                    self._save_checkpoint(final=False)
            self._run_all_validation(limit_batches=policy.limit_val_batches)
            if not loader_pass_complete:
                self._complete_loader_pass()
        self._save_checkpoint(final=True)

    def _run_step_loop(self, policy: StepLoopPolicy) -> None:
        while policy.should_continue(self.train_state):
            _set_sampler_epoch(self.train_loader, self.train_state.epoch_index)
            loader_pass_batches = self._train_loader_pass_batches(
                limit_train_batches=policy.limit_train_batches
            )
            resume_batch_idx = self._next_train_batch_index(
                loader_pass_batches=loader_pass_batches
            )
            loader_pass_complete = False
            stopped_for_policy = False
            if resume_batch_idx > 0 and self.strategy.is_main_process:
                self.log_sink.log_event(
                    name="resume_step_loop_cursor",
                    payload={
                        "epoch_index": self.train_state.epoch_index,
                        "skip_batches": resume_batch_idx,
                        "seen_batches": self.train_state.seen_batches,
                    },
                )
            saw_batch = False
            for batch_idx, batch in enumerate(self.train_loader):
                if batch_idx < resume_batch_idx:
                    continue
                if (
                    policy.limit_train_batches is not None
                    and batch_idx >= policy.limit_train_batches
                ):
                    break
                saw_batch = True
                previous_optimizer_step = self.train_state.optimizer_step
                self._train_micro_step(batch)
                loader_pass_complete = (
                    self._record_next_batch_cursor(
                        batch_idx=batch_idx,
                        loader_pass_batches=loader_pass_batches,
                    )
                    or loader_pass_complete
                )
                if self._should_run_validation_interval(
                    previous_optimizer_step=previous_optimizer_step
                ):
                    self._run_all_validation(limit_batches=policy.limit_val_batches)
                if (
                    self.train_state.optimizer_step != previous_optimizer_step
                    and self._should_save_checkpoint()
                ):
                    self._save_checkpoint(final=False)
                if not policy.should_continue(self.train_state):
                    stopped_for_policy = True
                    break
            if not saw_batch:
                raise ValueError(
                    "Step-loop training received no batches from the train dataloader."
                )
            if not loader_pass_complete and not stopped_for_policy:
                self._complete_loader_pass()
        self._run_all_validation(limit_batches=policy.limit_val_batches)
        self._save_checkpoint(final=True)

    def _next_train_batch_index(
        self,
        *,
        loader_pass_batches: int | None,
    ) -> int:
        next_batch_index = int(self.train_state.next_batch_index)
        if next_batch_index < 0:
            raise ValueError("Training cursor `next_batch_index` cannot be negative.")
        if (
            loader_pass_batches is not None
            and next_batch_index >= loader_pass_batches
            and next_batch_index != 0
        ):
            raise ValueError(
                "Training cursor `next_batch_index` must be smaller than the "
                "effective train-loader pass size."
            )
        return next_batch_index

    def _train_loader_pass_batches(
        self,
        *,
        limit_train_batches: int | None,
    ) -> int | None:
        try:
            epoch_batches = len(self.train_loader)
        except TypeError:
            epoch_batches = None
        limit = limit_train_batches
        if limit is not None:
            limit = max(0, int(limit))
            epoch_batches = (
                limit if epoch_batches is None else min(epoch_batches, limit)
            )
        return None if epoch_batches is None else max(0, int(epoch_batches))

    def _require_sized_train_loader(self, *, operation: str) -> None:
        try:
            len(self.train_loader)
        except TypeError as error:
            raise ValueError(
                f"{operation} requires a sized train dataloader. Unsized iterable "
                "loaders cannot provide an exact loader-boundary continuation "
                "cursor; implement `__len__` or use model-only checkpoints."
            ) from error

    def _record_next_batch_cursor(
        self,
        *,
        batch_idx: int,
        loader_pass_batches: int | None,
    ) -> bool:
        next_batch_index = int(batch_idx) + 1
        if loader_pass_batches is not None and next_batch_index >= loader_pass_batches:
            self._complete_loader_pass()
            return True
        self.train_state.next_batch_index = next_batch_index
        return False

    def _complete_loader_pass(self) -> None:
        self.train_state.epoch_index += 1
        self.train_state.next_batch_index = 0

    def _train_micro_step_with_numerical_guard(self, batch) -> None:
        from open_wam.training.numerical_guard import (
            BackwardProbe,
            TransformerLayerProbe,
            append_jsonl,
            backward_probe_enabled,
            configure_sdpa_backend,
            guard_directory,
            layout_records,
            loss_mask_count,
            optimizer_state_report,
            parameter_snapshot,
            rank_flags,
            relative_parameter_update,
            sample_records,
            save_failure_tensors,
            startup_record,
            summarize_gradients,
            tensor_report,
        )

        if not getattr(self, "_numerical_guard_announced", False):
            self._numerical_guard_announced = True
            self._numerical_layer_probe = TransformerLayerProbe()
            self._numerical_layer_probe.install(self.model)
            self._numerical_backward_probe = None
            if backward_probe_enabled():
                self._numerical_backward_probe = BackwardProbe()
                self._numerical_backward_probe.install(self.model)
            record = startup_record()
            record["sdpa"] = configure_sdpa_backend()
            record["rank"] = int(getattr(self.strategy, "rank", 0))
            append_jsonl(guard_directory(self) / f"rank{record['rank']}.jsonl", {
                "type": "startup",
                **record,
            })
            if int(record["rank"]) == 0 and callable(getattr(self.log_sink, "log_event", None)):
                self.log_sink.log_event(name="numerical_guard_start", payload=record)

        probe: TransformerLayerProbe = self._numerical_layer_probe
        probe.reset()
        backward_probe: BackwardProbe | None = getattr(self, "_numerical_backward_probe", None)
        if backward_probe is not None:
            backward_probe.reset()
        device_batch = self.step_executor.batch_adapter.move_to_device(
            batch, self.strategy.device
        )
        self.model.train()
        gradient_accumulation_steps = max(
            1, self.config.training.gradient_accumulation_steps
        )
        should_update = (
            self.train_state.global_step + 1
        ) % gradient_accumulation_steps == 0
        self.strategy.set_gradient_sync(self.model, enabled=should_update)
        stage = None
        forward_error = None
        result = None
        loss = None
        with self.strategy.autocast_context():
            try:
                result = self.step_executor.forward_train(device_batch)
                loss = result.loss / gradient_accumulation_steps
            except Exception as exc:  # noqa: BLE001 - recorded, then synchronized
                forward_error = exc
                stage = "forward"
        input_report = tensor_report(getattr(device_batch, "video_latents", None))
        text_report = tensor_report(getattr(device_batch, "text_context", None))
        if stage is None and (
            input_report.get("finite") is False or text_report.get("finite") is False
        ):
            stage = "input"
        if stage is None and forward_error is None and loss is not None:
            if not bool(torch.isfinite(loss.detach()).all().item()):
                stage = "loss"
        if stage is None and probe.first_nonfinite_layer is not None:
            stage = "forward"
        backward_error = None
        flow_pred = None
        if backward_probe is not None and result is not None:
            artifacts = getattr(getattr(result, "decoder_artifacts", None), "payload", None)
            candidate = getattr(artifacts, "flow_pred", None)
            if isinstance(candidate, torch.Tensor) and candidate.requires_grad:
                candidate.retain_grad()
                flow_pred = candidate
        if forward_error is None and loss is not None:
            try:
                self.strategy.backward(loss)
            except Exception as exc:  # noqa: BLE001 - recorded, then synchronized
                backward_error = exc
                stage = stage or "backward"
        if result is not None:
            self._accumulate_train_metrics(result.metrics)
        self.train_state.global_step += 1
        self.train_state.seen_batches += 1

        payload, aux = _guard_policy_payload(result)
        loss_mask = getattr(payload, "future_loss_mask", None)
        timesteps = getattr(payload, "timesteps", None)
        attention_mask = aux.get("attention_mask") if isinstance(aux, dict) else None
        diagnostics = getattr(result, "numerical_diagnostics", None) if result is not None else None
        rank = int(getattr(self.strategy, "rank", 0))
        record = {
            "type": "micro_step",
            "rank": rank,
            "global_step": int(self.train_state.global_step),
            "optimizer_step_before_update": int(self.train_state.optimizer_step),
            "will_update": bool(should_update),
            "samples": sample_records(device_batch),
            "input_latent": input_report,
            "text_embedding": text_report,
            "text_dropout": diagnostics,
            "timestep": tensor_report(timesteps),
            "valid_target_count": loss_mask_count(loss_mask),
            "layouts": layout_records(aux.get("layouts") if isinstance(aux, dict) else None),
            "attention_mask": tensor_report(attention_mask),
            "loss": None if loss is None else tensor_report(loss.detach()),
            "first_nonfinite_layer": probe.first_nonfinite_layer,
            "backward_probe": None if backward_probe is None else backward_probe.report(),
            "flow_pred_grad": None if flow_pred is None else tensor_report(flow_pred.grad),
            "stage": stage,
            "forward_error": None if forward_error is None else f"{type(forward_error).__name__}: {forward_error}",
            "backward_error": None if backward_error is None else f"{type(backward_error).__name__}: {backward_error}",
        }
        guard_path = guard_directory(self) / f"rank{rank}.jsonl"
        append_jsonl(guard_path, record)

        local_bad = stage is not None or forward_error is not None or backward_error is not None
        flags = rank_flags(local_bad, self.strategy.device)
        if any(flags):
            self._abort_numerical_failure(
                record=record,
                flags=flags,
                stage=stage or "peer",
                tensors={
                    "video_latents": getattr(device_batch, "video_latents", None),
                    "text_context": getattr(device_batch, "text_context", None),
                    "attention_mask": attention_mask,
                    "future_loss_mask": loss_mask,
                    "timesteps": timesteps,
                },
            )

        if not should_update:
            return

        self.strategy.unscale_(self.optimizer)
        distributed = bool(getattr(self.strategy, "distributed", False))
        grad_report = summarize_gradients(self.model, distributed=distributed)
        max_grad_norm = self.config.training.max_grad_norm
        if max_grad_norm is not None:
            clip_norm = self.strategy.clip_grad_norm_(self.model.parameters(), max_grad_norm)
            before = grad_report["grad_norm_before_clip"]
            after = None if before is None else min(float(before), float(max_grad_norm))
            grad_report["grad_norm_after_clip"] = after
            grad_report["clip_norm"] = None if not torch.isfinite(clip_norm) else float(clip_norm.detach().float().cpu().item())
        else:
            grad_report["grad_norm_after_clip"] = grad_report["grad_norm_before_clip"]
        grad_bad = not bool(grad_report["grad_finite"])
        grad_flags = rank_flags(grad_bad, self.strategy.device)
        record["gradient"] = grad_report
        append_jsonl(guard_path, {"type": "gradient", "rank": rank, **grad_report, "flags": grad_flags})
        if any(grad_flags):
            self._report_nonfinite_gradients()
            self._abort_numerical_failure(
                record={**record, "gradient": grad_report, "flags": grad_flags},
                flags=grad_flags,
                stage="gradient",
                tensors={},
            )

        snapshots = parameter_snapshot(self.model)
        _normalize_optimizer_state_dtypes(self.optimizer)
        self.strategy.optimizer_step(self.optimizer)
        self.scheduler.step()
        self.strategy.zero_grad(self.optimizer)
        self.strategy.set_gradient_sync(self.model, enabled=True)
        self.train_state.optimizer_step += 1

        parameter_report = relative_parameter_update(
            self.model, snapshots, distributed=distributed
        )
        optimizer_report = optimizer_state_report(self.optimizer)
        update_bad = (
            not parameter_report["parameters_finite"]
            or not optimizer_report["optimizer_state_finite"]
        )
        update_flags = rank_flags(update_bad, self.strategy.device)
        lr_after = float(self.scheduler.get_last_lr()[0])
        memory = {}
        if torch.cuda.is_available():
            memory = {
                "gpu_allocated_bytes": int(torch.cuda.memory_allocated()),
                "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            }
        update_record = {
            "type": "optimizer_step",
            "rank": rank,
            "optimizer_step": int(self.train_state.optimizer_step),
            "lr": lr_after,
            "gradient": grad_report,
            "parameters": parameter_report,
            "optimizer_state": optimizer_report,
            "memory": memory,
            "flags": update_flags,
        }
        append_jsonl(guard_path, update_record)
        if any(update_flags):
            self._abort_numerical_failure(
                record=update_record,
                flags=update_flags,
                stage="optimizer_update",
                tensors={},
            )

        metric_payload = self._finalize_accumulated_train_metrics()
        if "latent_mse" in metric_payload:
            metric_payload["latent_loss"] = metric_payload["latent_mse"]
        if "action_mse" in metric_payload:
            metric_payload["action_loss"] = metric_payload["action_mse"]
        metric_payload["lr"] = lr_after
        if grad_report["grad_norm_before_clip"] is not None:
            metric_payload["grad_norm"] = float(grad_report["grad_norm_before_clip"])
        if grad_report["grad_norm_after_clip"] is not None:
            metric_payload["grad_norm_after_clip"] = float(grad_report["grad_norm_after_clip"])
        if parameter_report["parameter_norm"] is not None:
            metric_payload["parameter_norm"] = float(parameter_report["parameter_norm"])
        if parameter_report["relative_parameter_update"] is not None:
            metric_payload["relative_parameter_update"] = float(
                parameter_report["relative_parameter_update"]
            )
        metric_payload["optimizer_state_finite"] = float(
            optimizer_report["optimizer_state_finite"]
        )
        if memory:
            metric_payload["gpu_peak_allocated_bytes"] = float(
                memory["gpu_peak_allocated_bytes"]
            )
        if (
            self.config.trainer.log_every_n_steps <= 1
            or self.train_state.optimizer_step % self.config.trainer.log_every_n_steps
            == 0
        ):
            self.log_sink.log_metrics(
                step=self.train_state.optimizer_step,
                phase="train",
                metrics=metric_payload,
            )

    def _abort_numerical_failure(
        self,
        *,
        record: dict,
        flags: list[int],
        stage: str,
        tensors: dict,
    ) -> None:
        from open_wam.training.numerical_guard import (
            append_jsonl,
            guard_directory,
            save_failure_tensors,
        )

        rank = int(getattr(self.strategy, "rank", 0))
        failure = {
            "type": "numerical_failure",
            "stage": stage,
            "rank": rank,
            "rank_flags": flags,
            "optimizer_step": int(self.train_state.optimizer_step),
            "global_step": int(self.train_state.global_step),
            "record": record,
        }
        directory = guard_directory(self) / f"rank{rank}" / f"failure_global_{self.train_state.global_step}"
        save_failure_tensors(directory, {**failure, **tensors})
        append_jsonl(guard_directory(self) / f"rank{rank}.jsonl", failure)
        if rank == 0 and callable(getattr(self.log_sink, "log_event", None)):
            self.log_sink.log_event(
                name="numerical_failure",
                payload={
                    "stage": stage,
                    "rank_flags": flags,
                    "optimizer_step": int(self.train_state.optimizer_step),
                    "global_step": int(self.train_state.global_step),
                    "dump": str(directory),
                },
            )
        print(
            f"[open_wam][numerical_guard] rank={rank} stage={stage} "
            f"global_step={self.train_state.global_step} flags={flags}",
            flush=True,
        )
        raise RuntimeError(
            "Non-finite numerical state detected at "
            f"{stage} on ranks {flags} before a further optimizer update. "
            f"Dump: {directory}"
        )

    def _train_micro_step(self, batch) -> None:
        from open_wam.training.numerical_guard import numerical_guard_enabled

        if numerical_guard_enabled():
            self._train_micro_step_with_numerical_guard(batch)
            return
        device_batch = self.step_executor.batch_adapter.move_to_device(
            batch, self.strategy.device
        )
        self.model.train()
        gradient_accumulation_steps = max(
            1, self.config.training.gradient_accumulation_steps
        )
        should_update = (
            self.train_state.global_step + 1
        ) % gradient_accumulation_steps == 0
        self.strategy.set_gradient_sync(self.model, enabled=should_update)
        with self.strategy.autocast_context():
            result = self.step_executor.forward_train(device_batch)
            loss = result.loss / gradient_accumulation_steps
        self.strategy.backward(loss)
        self.train_state.global_step += 1
        self.train_state.seen_batches += 1
        self._accumulate_train_metrics(result.metrics)

        if not should_update:
            return

        self.strategy.unscale_(self.optimizer)
        if self.config.training.max_grad_norm is not None:
            grad_norm = self.strategy.clip_grad_norm_(
                self.model.parameters(), self.config.training.max_grad_norm
            )
        else:
            grad_norm = None
        if grad_norm is not None and not torch.isfinite(grad_norm):
            self._report_nonfinite_gradients()
            raise RuntimeError(
                f"Non-finite gradient norm detected before optimizer step: {grad_norm.item()}."
            )
        _normalize_optimizer_state_dtypes(self.optimizer)
        self.strategy.optimizer_step(self.optimizer)
        self.scheduler.step()
        self.strategy.zero_grad(self.optimizer)
        self.strategy.set_gradient_sync(self.model, enabled=True)
        self.train_state.optimizer_step += 1

        metric_payload = self._finalize_accumulated_train_metrics()
        if "latent_mse" in metric_payload:
            metric_payload["latent_loss"] = metric_payload["latent_mse"]
        if "action_mse" in metric_payload:
            metric_payload["action_loss"] = metric_payload["action_mse"]
        metric_payload["lr"] = float(self.scheduler.get_last_lr()[0])
        if grad_norm is not None:
            metric_payload["grad_norm"] = float(grad_norm.item())
        if (
            self.config.trainer.log_every_n_steps <= 1
            or self.train_state.optimizer_step % self.config.trainer.log_every_n_steps
            == 0
        ):
            self.log_sink.log_metrics(
                step=self.train_state.optimizer_step,
                phase="train",
                metrics=metric_payload,
            )

    def _report_nonfinite_gradients(self, *, limit: int = 20) -> None:
        diagnostics: list[dict[str, object]] = []
        for name, param in self.model.named_parameters():
            grad = getattr(param, "grad", None)
            if grad is None:
                continue
            local_grad = _local_tensor_view(grad)
            finite = torch.isfinite(local_grad)
            if bool(finite.all().item()):
                continue
            nonfinite_count = int((~finite).sum().item())
            finite_abs = local_grad.detach().float().abs().masked_fill(~finite, 0.0)
            diagnostics.append(
                {
                    "rank": int(getattr(self.strategy, "rank", 0)),
                    "name": name,
                    "shape": tuple(int(value) for value in local_grad.shape),
                    "nonfinite_count": nonfinite_count,
                    "max_finite_abs": float(finite_abs.max().item())
                    if finite_abs.numel()
                    else 0.0,
                }
            )
            if len(diagnostics) >= limit:
                break
        if self.strategy.is_main_process:
            self.log_sink.log_event(
                name="nonfinite_gradients",
                payload={"diagnostics": diagnostics, "limit": int(limit)},
            )
        if os.getenv("OPEN_WAM_DEBUG_NONFINITE_GRADS", "0") == "1":
            for item in diagnostics:
                print(f"[open_wam][nonfinite_grad] {item}", flush=True)

    def _run_all_validation(self, *, limit_batches: int | None) -> None:
        current_step = int(self.train_state.optimizer_step)
        if getattr(self, "_last_validation_optimizer_step", None) == current_step:
            return
        ran_any = bool(self._run_validation(limit_batches=limit_batches))
        for run in getattr(self, "auxiliary_validation_runs", ()):
            ran = self._run_validation(
                loader=run.loader,
                phase=run.config.phase,
                limit_batches=run.config.max_batches,
                task=run.config,
            )
            ran_any = bool(ran) or ran_any
        if ran_any:
            self._last_validation_optimizer_step = current_step

    def _run_validation(
        self,
        *,
        loader: DataLoader | None = None,
        phase: str = "val",
        limit_batches: int | None,
        task: AuxiliaryValidationTaskConfig | None = None,
    ) -> bool:
        if limit_batches is not None and int(limit_batches) <= 0:
            return False
        if loader is None:
            loader = self.val_loader
        self.model.eval()
        metric_totals: dict[str, float] = {}
        metric_weight_total = 0
        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                if limit_batches is not None and batch_idx >= limit_batches:
                    break
                device_batch = self.step_executor.batch_adapter.move_to_device(
                    batch, self.strategy.device
                )
                with self.strategy.autocast_context():
                    result = self.step_executor.forward_train(device_batch)
                metric_weight = _validation_metric_weight(device_batch)
                for name, value in result.metrics.items():
                    metric_totals[name] = metric_totals.get(name, 0.0) + float(
                        value.item()
                    ) * metric_weight
                metric_weight_total += metric_weight
        global_metric_weight = float(
            self._distributed_sum(
                torch.tensor(float(metric_weight_total), device=self.strategy.device)
            ).item()
        )
        if global_metric_weight <= 0.0:
            return False
        averaged = {
            name: float(
                self._distributed_sum(
                    torch.tensor(value, device=self.strategy.device)
                ).item()
            )
            / global_metric_weight
            for name, value in metric_totals.items()
        }
        if task is not None:
            averaged.update(
                _auxiliary_validation_summary_metrics(
                    task=task,
                    metrics=averaged,
                    batch_count=global_metric_weight,
                    dynamics_metric_namespace=self.dynamics_metric_namespace,
                )
            )
        self.log_sink.log_metrics(
            step=self.train_state.optimizer_step, phase=phase, metrics=averaged
        )
        return True

    def _should_run_validation_interval(self, *, previous_optimizer_step: int) -> bool:
        trainer_config = getattr(getattr(self, "config", None), "trainer", None)
        interval = getattr(trainer_config, "validation_interval", None)
        if interval is None or interval <= 0:
            return False
        current_step = int(self.train_state.optimizer_step)
        if current_step <= 0 or current_step == int(previous_optimizer_step):
            return False
        if current_step % int(interval) != 0:
            return False
        return getattr(self, "_last_validation_optimizer_step", None) != current_step

    def _should_save_checkpoint(self) -> bool:
        trainer_config = getattr(getattr(self, "config", None), "trainer", None)
        save_interval = getattr(trainer_config, "save_interval", None)
        if save_interval is None or save_interval <= 0:
            return False
        return (
            self.train_state.optimizer_step > 0
            and self.train_state.optimizer_step % save_interval == 0
        )

    def _save_checkpoint(self, *, final: bool) -> None:
        if not _checkpointing_requested(self.config):
            return
        if (
            self.config.trainer.checkpoint_mode == CheckpointMode.FULL_TRAINING_STATE
            and not self.train_state.is_optimizer_boundary(
                self.config.training.gradient_accumulation_steps
            )
        ):
            raise ValueError(
                "Full training-state checkpoints require an optimizer boundary; "
                "partially accumulated gradients are not serialized."
            )
        checkpoint_dir = self.checkpoint_manager.checkpoint_dir_for_step(
            self.train_state.optimizer_step
        )
        if final and self.train_state.last_checkpoint_path == str(checkpoint_dir):
            return
        checkpoint_dir = self.checkpoint_manager.save(
            step=self.train_state.optimizer_step,
            model=self.strategy.unwrap_model(self.model),
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            train_state=self.train_state,
            strategy_state=self.strategy.state_dict(),
        )
        self.train_state.last_checkpoint_path = str(checkpoint_dir)
        if self.strategy.is_main_process:
            self.log_sink.log_event(
                name="checkpoint_saved",
                payload={
                    "path": str(checkpoint_dir),
                    "final": final,
                    "optimizer_step": self.train_state.optimizer_step,
                },
            )
        self.strategy.barrier()

    def _accumulate_train_metrics(self, metrics: dict[str, torch.Tensor]) -> None:
        gradient_accumulation_steps = max(
            1, self.config.training.gradient_accumulation_steps
        )
        for name, value in metrics.items():
            scaled_value = value.detach() / gradient_accumulation_steps
            self._accumulated_train_metrics.setdefault(name, []).append(scaled_value)

    def _finalize_accumulated_train_metrics(self) -> dict[str, float]:
        finalized: dict[str, float] = {}
        for name, values in self._accumulated_train_metrics.items():
            if not values:
                continue
            accumulated = torch.stack(values).sum()
            finalized[name] = float(self._distributed_mean(accumulated).item())
            finalized[f"max_{name}"] = float(self._distributed_max(accumulated).item())
        self._accumulated_train_metrics = {}
        return finalized

    def _distributed_mean(self, value: torch.Tensor) -> torch.Tensor:
        reduced = value.detach().float().clone()
        if dist.is_initialized():
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            reduced = reduced / float(dist.get_world_size())
        return reduced

    def _distributed_sum(self, value: torch.Tensor) -> torch.Tensor:
        reduced = value.detach().float().clone()
        if dist.is_initialized():
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        return reduced

    def _distributed_max(self, value: torch.Tensor) -> torch.Tensor:
        reduced = value.detach().float().clone()
        if dist.is_initialized():
            dist.all_reduce(reduced, op=dist.ReduceOp.MAX)
        return reduced


def _guard_policy_payload(result):
    output = getattr(result, "output", None)
    policy = getattr(output, "policy_output", None)
    artifacts = getattr(policy, "decoder_artifacts", None)
    payload = getattr(artifacts, "payload", None)
    aux = getattr(policy, "aux", None)
    if not isinstance(aux, dict):
        aux = {}
    return payload, aux


def _set_sampler_epoch(loader: DataLoader, epoch: int) -> None:
    set_epoch = getattr(getattr(loader, "sampler", None), "set_epoch", None)
    if callable(set_epoch):
        set_epoch(int(epoch))


def resolve_runtime_output_dir(config: ExperimentConfig) -> Path:
    root = (
        Path(config.trainer.default_root_dir)
        if config.trainer.default_root_dir
        else Path("runs")
    )
    return root / (config.trainer.run_name or config.name)
