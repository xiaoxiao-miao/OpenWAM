"""Serve the RoboDojo multiview video-then-action checkpoint over XPolicyLab observations.

The websocket transport stays in XPolicyLab. This module owns the training
contract: the 288×256 head-above-wrists canvas, causal Wan latents on the
15 Hz timeline, a raw 16-wide end-effector state, and a 16-step action chunk.
The first call encodes the current frame. Later calls keep the episode
session, stream-encode the newly observed 15 Hz frames, and commit those real
latents before the next prediction. The server tracks the 25 Hz control step,
places each prediction on the matching training row for the current phase,
and interpolates the gaps before the simulator executes them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from open_wam.data.condition_alignment import native_frame_index
from open_wam.data.preparation.multiview.layout import Layout, Placement, render_frame

STATE_DIM = 16
POSE_DIM = 7
REPLAN_STEPS = 16
ACTIONS_PER_LATENT = 4
LATENT_STRIDE_FRAMES = 4
VIDEO_FPS = 15.0
CONTROL_FPS = 25.0
_OFFSET_TABLE_LIMIT = 10_000

# Frozen from the multiview manifest. make_layout() is not called again:
# these placements are the canvas the stored latents were encoded from.
TRAINING_LAYOUT = Layout(
    width=256,
    height=288,
    kind="head_above_left_right",
    placements=(
        Placement("observation.images.cam_high", 640, 480, 0.4, 0.0, 0.0, 0),
        Placement("observation.images.cam_left_wrist", 640, 480, 0.2, 0.0, 192.0, 0),
        Placement("observation.images.cam_right_wrist", 640, 480, 0.2, 128.0, 192.0, 0),
    ),
)

# XPolicyLab camera slot -> training camera name.
CAMERA_SLOTS = {
    "cam_head": "observation.images.cam_high",
    "cam_left_wrist": "observation.images.cam_left_wrist",
    "cam_right_wrist": "observation.images.cam_right_wrist",
}

_ARM_FIELDS = (
    ("left_ee_pose", "left_ee_joint_state", 0),
    ("right_ee_pose", "right_ee_joint_state", 8),
)


def pack_bimanual_state(state: Mapping[str, Any]) -> np.ndarray:
    """Pack env-relative poses into the training vector.

    Each arm is ``x, y, z, qw, qx, qy, qz, gripper``. Left arm occupies the
    first eight numbers. Values stay raw: this recipe has no normalization.
    """

    packed = np.empty((STATE_DIM,), dtype=np.float32)
    for pose_key, grip_key, offset in _ARM_FIELDS:
        if pose_key not in state or grip_key not in state:
            raise KeyError(f"obs['state'] is missing {pose_key} or {grip_key}.")
        pose = np.asarray(state[pose_key], dtype=np.float32).reshape(-1)
        grip = np.asarray(state[grip_key], dtype=np.float32).reshape(-1)
        if pose.shape != (POSE_DIM,):
            raise ValueError(f"{pose_key} must have shape ({POSE_DIM},), got {pose.shape}.")
        if grip.shape != (1,):
            raise ValueError(f"{grip_key} must have shape (1,), got {grip.shape}.")
        packed[offset : offset + POSE_DIM] = pose
        packed[offset + POSE_DIM] = grip[0]
    if not np.isfinite(packed).all():
        raise ValueError("Proprio state contains a non-finite value.")
    return packed


def unpack_bimanual_actions(actions: np.ndarray) -> list[dict[str, np.ndarray]]:
    """Split a raw ``[steps, 16]`` chunk into XPolicyLab EE dictionaries."""

    chunk = np.asarray(actions, dtype=np.float32)
    if chunk.ndim != 2 or chunk.shape[1] != STATE_DIM or chunk.shape[0] < 1:
        raise ValueError(f"Expected action chunk [steps, {STATE_DIM}], got {chunk.shape}.")
    if not np.isfinite(chunk).all():
        raise ValueError("Action chunk contains a non-finite value.")
    steps: list[dict[str, np.ndarray]] = []
    for row in chunk:
        one: dict[str, np.ndarray] = {}
        for pose_key, grip_key, offset in _ARM_FIELDS:
            one[pose_key] = np.ascontiguousarray(row[offset : offset + POSE_DIM])
            one[grip_key] = np.ascontiguousarray(row[offset + POSE_DIM : offset + POSE_DIM + 1])
        steps.append(one)
    return steps


def _native_control_row(frame_id: int) -> int:
    return native_frame_index(
        int(frame_id),
        timebase_fps=VIDEO_FPS,
        source_fps=CONTROL_FPS,
        episode_length=_OFFSET_TABLE_LIMIT,
    )


def control_step_for_video_frame(frame_id: int) -> int:
    """Map one 15 Hz frame id onto the 25 Hz control step used at training."""

    frame = int(frame_id)
    if frame < 0:
        raise ValueError(f"Video frame must be non-negative, got {frame_id}.")
    return _native_control_row(frame)


def is_training_control_step(control_step: int) -> bool:
    """Training rows are exactly the control steps that a 15 Hz frame maps to."""

    try:
        video_frame_for_control_step(control_step)
    except ValueError:
        return False
    return True


def observed_video_frames_after(previous_frame: int, current_frame: int) -> list[int]:
    """Return the newly observed 15 Hz frames between two replans.

    A full chunk advances 16 training actions, which is 16 video frames and
    4 causal latent frames. The previous frame is already in the session.
    """

    start = int(previous_frame)
    end = int(current_frame)
    if end <= start:
        raise ValueError(
            f"Observed video must advance, got previous={previous_frame}, current={current_frame}."
        )
    frames = list(range(start + 1, end + 1))
    if len(frames) % LATENT_STRIDE_FRAMES:
        raise ValueError(
            "Observed video frames must fill complete causal latent groups of "
            f"{LATENT_STRIDE_FRAMES}, got {len(frames)} frames from {start} to {end}."
        )
    return frames


def latent_end_video_frames(observed_frames: Sequence[int]) -> list[int]:
    """Last 15 Hz frame of each new causal latent in an observed interval."""

    frames = [int(frame) for frame in observed_frames]
    if not frames or len(frames) % LATENT_STRIDE_FRAMES:
        raise ValueError(
            "Latent proprio anchors need a positive multiple of "
            f"{LATENT_STRIDE_FRAMES} observed frames, got {len(frames)}."
        )
    return frames[LATENT_STRIDE_FRAMES - 1 :: LATENT_STRIDE_FRAMES]


def video_frame_for_control_step(control_step: int) -> int:
    """Return the 15 Hz frame whose training row is ``control_step``.

    Training maps 15 Hz ids onto 25 Hz rows with ``native_frame_index``. The
    image of that map is exactly the control steps where
    ``step % 5 in (0, 2, 3)``. Replanning is only valid on those rows.
    """

    step = int(control_step)
    if step < 0:
        raise ValueError(f"Control step must be non-negative, got {control_step}.")
    estimate = int(round(step * VIDEO_FPS / CONTROL_FPS))
    for frame_id in range(max(0, estimate - 2), estimate + 3):
        if _native_control_row(frame_id) == step:
            return frame_id
    raise ValueError(
        f"Control step {step} is not a 15 Hz training row. "
        "Replan only when the current observation sits on the mapped 25 Hz grid."
    )


def future_action_control_offsets(
    action_count: int,
    *,
    current_control_step: int = 0,
) -> list[int]:
    """Map the next ``action_count`` 15 Hz frames onto relative 25 Hz steps.

    Inference keeps the current frame as the prefix and returns actions for
    the following video frames. Frame ids use the same nearest-row rule as
    training: ``native_frame_index`` with a 15 Hz timebase and 25 Hz source.
    Relative offsets depend on the current absolute control step, because
    that nearest-row map is not shift-invariant.
    """

    if action_count <= 0:
        raise ValueError(f"Expected a positive action count, got {action_count}.")
    current_frame = video_frame_for_control_step(current_control_step)
    current_row = int(current_control_step)
    return [
        _native_control_row(current_frame + offset) - current_row
        for offset in range(1, action_count + 1)
    ]


def _normalize_quaternion_wxyz(quat: np.ndarray) -> np.ndarray:
    values = np.asarray(quat, dtype=np.float32).reshape(4)
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= 1e-6:
        raise ValueError(f"Quaternion must have a non-zero finite norm, got {values.tolist()}.")
    return values / norm


def _slerp_wxyz(start: np.ndarray, end: np.ndarray, alpha: float) -> np.ndarray:
    left = _normalize_quaternion_wxyz(start)
    right = _normalize_quaternion_wxyz(end)
    dot = float(np.dot(left, right))
    if dot < 0.0:
        right = -right
        dot = -dot
    if dot > 0.9995:
        blended = left + float(alpha) * (right - left)
        return _normalize_quaternion_wxyz(blended)
    theta = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    scale = float(np.sin(theta))
    weight_left = float(np.sin((1.0 - alpha) * theta) / scale)
    weight_right = float(np.sin(alpha * theta) / scale)
    return _normalize_quaternion_wxyz(weight_left * left + weight_right * right)


def _interpolate_bimanual_pose(start: np.ndarray, end: np.ndarray, alpha: float) -> np.ndarray:
    blended = np.empty((STATE_DIM,), dtype=np.float32)
    for offset in (0, 8):
        blended[offset : offset + 3] = (1.0 - alpha) * start[offset : offset + 3] + alpha * end[offset : offset + 3]
        blended[offset + 3 : offset + 7] = _slerp_wxyz(
            start[offset + 3 : offset + 7],
            end[offset + 3 : offset + 7],
            alpha,
        )
        blended[offset + 7] = (1.0 - alpha) * start[offset + 7] + alpha * end[offset + 7]
    return blended


def densify_training_actions_to_control_rate(
    predicted: np.ndarray,
    current_state: np.ndarray,
    *,
    current_control_step: int = 0,
) -> np.ndarray:
    """Expand a training-rate action chunk into consecutive 25 Hz commands.

    ``predicted[k]`` is the pose at
    ``future_action_control_offsets(..., current_control_step=...)[k]``.
    The current observation is the knot at relative step 0. Each returned row
    is the absolute pose to command on the next 25 Hz control step.
    """

    chunk = np.asarray(predicted, dtype=np.float32)
    state = np.asarray(current_state, dtype=np.float32).reshape(-1)
    if chunk.ndim != 2 or chunk.shape[1] != STATE_DIM or chunk.shape[0] < 1:
        raise ValueError(f"Expected predicted actions [steps, {STATE_DIM}], got {chunk.shape}.")
    if state.shape != (STATE_DIM,):
        raise ValueError(f"Expected current state [{STATE_DIM}], got {state.shape}.")
    if not np.isfinite(chunk).all() or not np.isfinite(state).all():
        raise ValueError("Training-rate actions and the current state must be finite.")

    offsets = future_action_control_offsets(
        int(chunk.shape[0]),
        current_control_step=int(current_control_step),
    )
    knots_t = [0, *offsets]
    knots_p = np.concatenate([state[None, :], chunk], axis=0)
    dense = np.empty((offsets[-1], STATE_DIM), dtype=np.float32)
    knot = 0
    for step in range(1, offsets[-1] + 1):
        while knot + 1 < len(knots_t) and knots_t[knot + 1] < step:
            knot += 1
        start_t = knots_t[knot]
        end_t = knots_t[knot + 1]
        if end_t == start_t:
            dense[step - 1] = knots_p[knot + 1]
            continue
        alpha = (step - start_t) / float(end_t - start_t)
        dense[step - 1] = _interpolate_bimanual_pose(knots_p[knot], knots_p[knot + 1], alpha)
    return dense


def observation_rgb(image: Any, *, name: str) -> np.ndarray:
    """Return a contiguous uint8 RGB frame. The server has already decoded it."""

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] < 3 or 0 in array.shape:
        raise ValueError(f"{name} must be an (H, W, 3) image, got {array.shape}.")
    array = np.array(array[:, :, :3], copy=True)
    if np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if float(np.nanmax(array)) <= 1.5 else 1.0
        array = np.clip(array * scale, 0, 255)
    return np.ascontiguousarray(array.astype(np.uint8))


def composite_training_canvas(frames_by_camera: Mapping[str, np.ndarray]) -> np.ndarray:
    """Rasterize the three training cameras onto the 288×256 canvas."""

    import cv2

    prepared: dict[str, np.ndarray] = {}
    for placement in TRAINING_LAYOUT.placements:
        frame = frames_by_camera.get(placement.camera)
        if frame is None:
            raise KeyError(f"Missing camera {placement.camera}.")
        image = observation_rgb(frame, name=placement.camera)
        target = (placement.source_width, placement.source_height)
        if image.shape[:2] != (placement.source_height, placement.source_width):
            image = cv2.resize(image, target, interpolation=cv2.INTER_LINEAR)
        prepared[placement.camera] = image
    canvas = render_frame(prepared, TRAINING_LAYOUT)
    if canvas.shape != (TRAINING_LAYOUT.height, TRAINING_LAYOUT.width, 3):
        raise RuntimeError(f"Canvas shape {canvas.shape} does not match the training layout.")
    return canvas


def canvas_clip(canvas_hwc: np.ndarray) -> torch.Tensor:
    """uint8 HWC canvas -> float ``[1, 3, H, W]`` in ``[0, 1]``."""

    if canvas_hwc.shape != (TRAINING_LAYOUT.height, TRAINING_LAYOUT.width, 3):
        raise ValueError(f"Unexpected canvas shape {canvas_hwc.shape}.")
    clip = torch.from_numpy(np.ascontiguousarray(canvas_hwc)).permute(2, 0, 1).float().div_(255.0)
    return clip.unsqueeze(0).clamp_(0.0, 1.0)


def latent_to_model(latent_thwc: torch.Tensor) -> torch.Tensor:
    """``[T, H, W, C]`` encoder output -> ``[1, C, T, H, W]``."""

    if latent_thwc.ndim != 4:
        raise ValueError(f"Expected one latent clip [T, H, W, C], got {tuple(latent_thwc.shape)}.")
    if int(latent_thwc.shape[0]) != 1:
        raise ValueError(f"One RGB frame must encode to one latent frame, got {int(latent_thwc.shape[0])}.")
    return latent_thwc.permute(3, 0, 1, 2).unsqueeze(0).contiguous()


def canvases_to_video(canvases: Sequence[np.ndarray]) -> torch.Tensor:
    """Stack training canvases into float ``[1, 3, T, H, W]`` in ``[0, 1]``."""

    if not canvases:
        raise ValueError("Expected at least one canvas to encode.")
    frames = [canvas_clip(canvas)[0] for canvas in canvases]
    return torch.stack(frames, dim=1).unsqueeze(0).contiguous()


def instruction_text(obs: Mapping[str, Any], *, default: str | None) -> str:
    value = obs.get("instruction", obs.get("task_instruction"))
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, np.ndarray):
        value = value.item() if value.shape == () else (value.reshape(-1)[0] if value.size else None)
    if isinstance(value, (bytes, np.bytes_)):
        value = bytes(value).decode("utf-8")
    text = "" if value is None else str(value).strip()
    if not text:
        text = "" if default is None else default.strip()
    if not text:
        raise ValueError("Observation is missing instruction text.")
    return text


def collect_camera_frames(obs: Mapping[str, Any]) -> dict[str, np.ndarray]:
    vision = obs.get("vision")
    if not isinstance(vision, Mapping):
        raise ValueError("obs['vision'] must map camera name -> {'color': image}.")
    frames: dict[str, np.ndarray] = {}
    for slot, camera in CAMERA_SLOTS.items():
        camera_obs = vision.get(slot)
        if not isinstance(camera_obs, Mapping) or "color" not in camera_obs:
            raise KeyError(f"Missing vision/{slot}/color.")
        frames[camera] = observation_rgb(camera_obs["color"], name=f"vision/{slot}/color")
    return frames


@dataclass
class _Episode:
    instruction: str
    observation: Mapping[str, Any]
    sim_step: int = 0
    observed_updates: int = 0
    encoded_video_frame: int = -1
    canvases: dict[int, np.ndarray] = None  # type: ignore[assignment]
    states: dict[int, np.ndarray] = None  # type: ignore[assignment]
    session: Any = None
    streaming_vae: Any = None
    pending_actions: np.ndarray | None = None
    pending_dense_steps: int = 0
    encoded_control_end: int = 0

    def __post_init__(self) -> None:
        if self.canvases is None:
            self.canvases = {}
        if self.states is None:
            self.states = {}


class RoboDojoVTAServer:
    """One loaded checkpoint. An episode keeps real observed video history."""

    def __init__(
        self,
        *,
        config_path: str | Path,
        checkpoint_path: str | Path,
        vae_path: str | Path,
        device: str = "cuda",
        replan_steps: int = REPLAN_STEPS,
        default_instruction: str | None = None,
    ) -> None:
        self.replan_steps = int(replan_steps)
        if self.replan_steps <= 0:
            raise ValueError(f"replan_steps must be positive, got {self.replan_steps}.")
        self.default_instruction = default_instruction
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is required to serve this checkpoint, got device {device}.")
        self._episodes: dict[int, _Episode] = {}
        self._load(Path(config_path), Path(checkpoint_path), Path(vae_path))

    def reset(self) -> None:
        self._episodes.clear()

    def update_observations(self, observations: Sequence[Mapping[str, Any]]) -> None:
        if not observations:
            raise ValueError("update_obs received an empty observation list.")
        for index, obs in enumerate(observations):
            env_idx = int(obs.get("env_idx", index))
            instruction = instruction_text(obs, default=self.default_instruction)
            current = self._episodes.get(env_idx)
            if current is not None and current.instruction != instruction:
                raise ValueError(
                    f"env {env_idx} instruction changed from {current.instruction!r} to {instruction!r}. "
                    "Call reset() between tasks."
                )
            if current is None:
                episode = _Episode(instruction=instruction, observation=obs, sim_step=0)
            else:
                episode = current
                episode.observation = obs
                episode.observed_updates += 1
                episode.sim_step = int(episode.observed_updates)
            self._record_training_observation(episode)
            self._episodes[env_idx] = episode

    def actions_for(self, env_indices: Sequence[int]) -> list[list[dict[str, np.ndarray]]]:
        if not env_indices:
            raise ValueError("get_action received an empty env list.")
        missing = [int(env_idx) for env_idx in env_indices if int(env_idx) not in self._episodes]
        if missing:
            raise ValueError(f"No observation for env_idx {missing}. Call update_obs first.")
        return [self._actions_from_observation(int(env_idx)) for env_idx in env_indices]

    def _load(self, config_path: Path, checkpoint_path: Path, vae_path: Path) -> None:
        from open_wam.configs import load_experiment_config
        from open_wam.models.visual_tower.vae_encoding import load_vae
        from open_wam.pipelines import VariantRolloutRunner, build_variant_pipeline_from_config
        from open_wam.runtime.checkpoints import (
            CheckpointCompatibilityPolicy,
            load_pipeline_checkpoint,
        )

        config = load_experiment_config(config_path.expanduser())
        pipeline = build_variant_pipeline_from_config(config)
        report = load_pipeline_checkpoint(
            pipeline,
            checkpoint_path.expanduser(),
            map_location=torch.device("cpu"),
            compatibility=CheckpointCompatibilityPolicy.ALLOW_CHECKPOINT_SUPERSET,
        )
        if report.missing_keys or report.unexpected_keys:
            raise RuntimeError(
                "Checkpoint load is not an exact model match: "
                f"missing={len(report.missing_keys)} unexpected={len(report.unexpected_keys)}."
            )
        self.pipeline = pipeline.to(self.device).eval()
        self.runner = VariantRolloutRunner(self.pipeline)
        self.vae = load_vae(str(vae_path.expanduser()), self.device, torch.bfloat16)

    def _record_training_observation(self, episode: _Episode) -> None:
        if not is_training_control_step(episode.sim_step):
            return
        frame_id = video_frame_for_control_step(episode.sim_step)
        episode.canvases[frame_id] = composite_training_canvas(
            collect_camera_frames(episode.observation)
        )
        episode.states[frame_id] = pack_bimanual_state(episode.observation["state"])

    def _streaming_encoder(self, episode: _Episode):
        from open_wam.models.visual_tower.reference_assets import WanVAEStreamingWrapper

        if episode.streaming_vae is None:
            episode.streaming_vae = WanVAEStreamingWrapper(self.vae)
        return episode.streaming_vae

    def _encode_canvases(
        self,
        episode: _Episode,
        canvases: Sequence[np.ndarray],
        *,
        reset_cache: bool,
    ) -> torch.Tensor:
        """Stream-encode 15 Hz canvases into normalized ``[1, C, T, H, W]`` latents."""

        encoder = self._streaming_encoder(episode)
        if reset_cache:
            encoder.clear_cache()
        video = canvases_to_video(canvases).to(device=self.device, dtype=torch.float32)
        scaled = (video * 2.0 - 1.0).to(dtype=next(self.vae.parameters()).dtype)
        with torch.no_grad():
            encoded = encoder.encode_chunk(scaled)
        mu, _ = torch.chunk(encoded, 2, dim=1)
        mean = torch.tensor(self.vae.config.latents_mean, device=mu.device).view(1, -1, 1, 1, 1)
        std = torch.tensor(self.vae.config.latents_std, device=mu.device).view(1, -1, 1, 1, 1)
        return ((mu.float() - mean) * (1.0 / std)).to(device=self.device)

    def _require_frame(self, episode: _Episode, frame_id: int) -> tuple[np.ndarray, np.ndarray]:
        canvas = episode.canvases.get(int(frame_id))
        state = episode.states.get(int(frame_id))
        if canvas is None or state is None:
            step = control_step_for_video_frame(frame_id)
            raise ValueError(
                f"Missing observation for 15 Hz frame {frame_id} at control step {step}. "
                "The client must send update_obs after every executed action."
            )
        return canvas, state

    def _commit_observed_history(self, episode: _Episode, current_frame: int) -> torch.Tensor:
        from open_wam.models.policy_variants import (
            PolicyExecutionCommit,
            PolicyObservedHistory,
        )

        if episode.session is None or episode.session.policy_state is None:
            raise RuntimeError("Observed history requires a preceding prediction.")
        if episode.pending_actions is None:
            raise RuntimeError("Observed history requires the executed training actions.")
        observed_frames = observed_video_frames_after(episode.encoded_video_frame, current_frame)
        if len(observed_frames) != int(episode.pending_actions.shape[0]):
            raise ValueError(
                "Executed video frames must match the previous training action chunk: "
                f"frames={len(observed_frames)}, actions={int(episode.pending_actions.shape[0])}."
            )
        canvases = [self._require_frame(episode, frame_id)[0] for frame_id in observed_frames]
        latents = self._encode_canvases(episode, canvases, reset_cache=False)
        expected_latents = len(observed_frames) // LATENT_STRIDE_FRAMES
        if int(latents.shape[2]) != expected_latents:
            raise RuntimeError(
                "Streaming VAE produced "
                f"{int(latents.shape[2])} latents for {len(observed_frames)} frames, "
                f"expected {expected_latents}."
            )
        proprio = np.stack(
            [self._require_frame(episode, frame_id)[1] for frame_id in latent_end_video_frames(observed_frames)],
            axis=0,
        )
        source_actions = torch.as_tensor(
            episode.pending_actions, dtype=torch.float32, device=self.device
        )
        adapter = self.pipeline.action_adapter
        model_actions = source_actions if adapter is None else adapter.to_model(source_actions)
        speculative = episode.session.policy_state.speculative_span
        if speculative is None:
            raise RuntimeError("The previous prediction did not publish a speculative span.")
        history = PolicyObservedHistory(
            video_latents=latents,
            observation_frame_count=len(observed_frames),
            action_history=model_actions.unsqueeze(0),
            proprio_history=torch.as_tensor(proprio, dtype=torch.float32, device=self.device),
            execution_commit=PolicyExecutionCommit(
                speculative_span=speculative,
                executed_frame_count=expected_latents,
            ),
        )
        update = self.runner.reconcile_observed_history(session=episode.session, history=history)
        if not update.applied:
            raise RuntimeError("Policy refused the observed execution interval.")
        episode.session = update.session
        episode.encoded_video_frame = int(current_frame)
        return latents[:, :, -1:]

    @torch.inference_mode()
    def _actions_from_observation(self, env_idx: int) -> list[dict[str, np.ndarray]]:
        from open_wam.models.policy_variants import PolicyInferContext

        episode = self._episodes[int(env_idx)]
        current_frame = video_frame_for_control_step(episode.sim_step)
        self._record_training_observation(episode)
        canvas, state = self._require_frame(episode, current_frame)
        task = (episode.instruction,)
        if episode.session is None:
            if current_frame != 0 or episode.sim_step != 0:
                raise ValueError(
                    "An episode must start from control step 0 before history can accumulate."
                )
            latents = self._encode_canvases(episode, [canvas], reset_cache=True)
            if int(latents.shape[2]) != 1:
                raise RuntimeError(
                    f"The first RGB frame must encode to one latent, got {int(latents.shape[2])}."
                )
            episode.encoded_video_frame = 0
            episode.session = self.runner.reset(task_text=task)
        else:
            if episode.pending_dense_steps <= 0:
                raise RuntimeError("The previous action chunk did not record its control length.")
            if episode.sim_step != episode.encoded_control_end:
                raise ValueError(
                    "Replan observation is not the end of the previous executed chunk: "
                    f"step={episode.sim_step}, expected={episode.encoded_control_end}."
                )
            latents = self._commit_observed_history(episode, current_frame)
        proprio = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        step = self.runner.infer_step(
            session=episode.session,
            context=PolicyInferContext(state=proprio, task_text=task),
            video_latents=latents,
        )
        if step.action_plan is None:
            raise RuntimeError("Inference returned no action plan.")
        episode.session = step.session
        source = self.pipeline.action_adapter.to_source(step.action_plan.actions)
        rows = source.detach().to(dtype=torch.float32, device="cpu").numpy()
        if rows.ndim == 3 and rows.shape[0] == 1:
            rows = rows[0]
        rows = rows[: self.replan_steps]
        dense = densify_training_actions_to_control_rate(
            rows,
            state,
            current_control_step=episode.sim_step,
        )
        episode.pending_actions = np.array(rows, dtype=np.float32, copy=True)
        episode.pending_dense_steps = int(dense.shape[0])
        episode.encoded_control_end = int(episode.sim_step) + int(dense.shape[0])
        return unpack_bimanual_actions(dense)
