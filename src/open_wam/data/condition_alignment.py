"""Frame-id alignment shared by condition encoding and action supervision.

Condition slot ``j`` reads the raw frame just before latent ``j + 1`` when
``source_frame_offset`` is -1. That position is an index into ``frame_ids``;
the value stored there is the frame number the original encoder recorded.
Single-view payloads store native frame numbers. Multi-view payloads store
indices on ``frame_id_timebase_fps``, which are converted back to the raw
table's clock only when that timebase is present and differs from the source.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from open_wam.data.latent_temporal import (
    CONDITION_SOURCE_FRAME_POLICY_NEXT_LATENT_SOURCE_OFFSET,
    latent_raw_boundaries,
)

__all__ = [
    "CONDITION_SOURCE_FRAME_OFFSET",
    "CONDITION_SOURCE_FRAME_POLICY",
    "align_latent_window_supervision",
    "condition_source_frame_indices",
    "native_frame_index",
]

CONDITION_SOURCE_FRAME_OFFSET = -1
CONDITION_SOURCE_FRAME_POLICY = CONDITION_SOURCE_FRAME_POLICY_NEXT_LATENT_SOURCE_OFFSET


def condition_source_frame_indices(
    *,
    frame_ids: Sequence[int],
    latent_num_frames: int,
    source_frame_offset: int = CONDITION_SOURCE_FRAME_OFFSET,
) -> list[int]:
    """Return the recorded frame number for each condition latent slot."""

    if latent_num_frames <= 0:
        raise ValueError(f"Expected positive latent_num_frames, got {latent_num_frames}.")
    if not frame_ids:
        raise ValueError("Expected non-empty frame_ids.")
    raw_count = len(frame_ids)
    boundaries = latent_raw_boundaries(
        raw_frame_count=raw_count,
        latent_num_frames=int(latent_num_frames),
        layout="wan_causal_stride4",
    )
    indices: list[int] = []
    for latent_index in range(int(latent_num_frames)):
        boundary_index = min(int(latent_index) + 1, len(boundaries) - 1)
        raw_position = int(boundaries[boundary_index]) + int(source_frame_offset)
        raw_position = max(0, min(raw_position, raw_count - 1))
        indices.append(int(frame_ids[raw_position]))
    return indices


def native_frame_index(
    frame_id: int,
    *,
    timebase_fps: float | None,
    source_fps: float | None,
    episode_length: int,
) -> int:
    """Map one stored frame id onto a row of the raw episode table."""

    if episode_length <= 0:
        raise ValueError(f"Expected a positive episode length, got {episode_length}.")
    if (
        timebase_fps is None
        or source_fps is None
        or abs(float(timebase_fps) - float(source_fps)) <= 1e-3
    ):
        index = int(frame_id)
    else:
        exact = int(frame_id) * float(source_fps) / float(timebase_fps)
        lower = math.floor(exact)
        upper = math.ceil(exact)
        # An exact halfway timestamp keeps the earlier source frame.
        index = lower if abs(lower - exact) <= abs(upper - exact) else upper
    if index < 0 or index >= int(episode_length):
        raise IndexError(
            f"Frame id {frame_id} maps to native row {index}, outside episode length {episode_length}."
        )
    return int(index)


def align_latent_window_supervision(
    *,
    frame_ids: Sequence[int],
    latent_indices: Sequence[int],
    latent_num_frames: int,
    actions_per_latent: int,
    action_rows: torch.Tensor,
    state_rows: torch.Tensor,
    timebase_fps: float | None,
    source_fps: float | None,
    state_horizon: int,
) -> dict[str, torch.Tensor]:
    """Build action, state, and per-latent proprio tensors for one latent window.

    Each latent owns ``actions_per_latent`` action rows. Wan's first latent
    covers one raw frame and later latents cover four, so a short span is
    right-aligned and the leading rows stay masked. Values are copied from
    the raw table; they are not resized or reordered.
    """

    if actions_per_latent <= 0:
        raise ValueError(f"Expected positive actions_per_latent, got {actions_per_latent}.")
    if state_horizon <= 0:
        raise ValueError(f"Expected positive state_horizon, got {state_horizon}.")
    if not latent_indices:
        raise ValueError("Expected at least one latent index.")
    if action_rows.ndim != 2 or state_rows.ndim != 2:
        raise ValueError("Action and state tables must have shape [frames, dim].")
    if action_rows.shape[0] != state_rows.shape[0]:
        raise ValueError("Action and state tables must cover the same episode rows.")
    action_dim = int(action_rows.shape[1])
    state_dim = int(state_rows.shape[1])
    if action_dim <= 0 or state_dim <= 0:
        raise ValueError("Action and state tables must have a positive vector width.")
    boundaries = latent_raw_boundaries(
        raw_frame_count=len(frame_ids),
        latent_num_frames=int(latent_num_frames),
        layout="wan_causal_stride4",
    )
    episode_length = int(action_rows.shape[0])
    action_groups: list[torch.Tensor] = []
    action_masks: list[torch.Tensor] = []
    proprio: list[torch.Tensor] = []
    proprio_mask: list[torch.Tensor] = []
    anchor_native: int | None = None
    for position, latent_index in enumerate(int(value) for value in latent_indices):
        if latent_index < 0 or latent_index >= int(latent_num_frames):
            raise IndexError(
                f"Latent index {latent_index} is outside sidecar length {latent_num_frames}."
            )
        span = [int(frame_ids[raw]) for raw in range(boundaries[latent_index], boundaries[latent_index + 1])]
        if not span:
            raise ValueError(f"Latent {latent_index} has an empty raw-frame span.")
        if len(span) > actions_per_latent:
            raise ValueError(
                f"Latent {latent_index} covers {len(span)} raw frames, "
                f"above actions_per_latent={actions_per_latent}."
            )
        native = [
            native_frame_index(
                frame_id,
                timebase_fps=timebase_fps,
                source_fps=source_fps,
                episode_length=episode_length,
            )
            for frame_id in span
        ]
        group = action_rows.new_zeros((actions_per_latent, action_dim))
        mask = action_rows.new_zeros((actions_per_latent, action_dim))
        offset = actions_per_latent - len(native)
        for slot, row_index in enumerate(native):
            group[offset + slot] = action_rows[row_index]
            mask[offset + slot] = 1
        action_groups.append(group)
        action_masks.append(mask)
        proprio.append(state_rows[native[-1]])
        proprio_mask.append(state_rows.new_ones(state_dim))
        if position == 0:
            anchor_native = native[-1]
    if anchor_native is None:
        raise ValueError("Expected a state anchor frame.")
    history = [anchor_native]
    cursor = anchor_native
    while len(history) < int(state_horizon):
        cursor -= 1
        history.append(cursor)
    history.reverse()
    state = state_rows.new_zeros((int(state_horizon), state_dim))
    state_mask = state_rows.new_zeros((int(state_horizon), state_dim))
    for slot, row_index in enumerate(history):
        if row_index < 0:
            continue
        state[slot] = state_rows[row_index]
        state_mask[slot] = 1
    return {
        "actions": torch.cat(action_groups, dim=0).contiguous(),
        "action_mask": torch.cat(action_masks, dim=0).contiguous(),
        "state": state.contiguous(),
        "state_mask": state_mask.contiguous(),
        "proprio_context_frames": torch.stack(proprio, dim=0).contiguous(),
        "proprio_context_frames_mask": torch.stack(proprio_mask, dim=0).contiguous(),
    }
