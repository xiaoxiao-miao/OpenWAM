"""Canvas and 16-d EE packing for the RoboDojo VTA server. No checkpoint is loaded."""

from __future__ import annotations

import numpy as np

import pytest

from open_wam.data.condition_alignment import native_frame_index
from open_wam.serving.robodojo_vta import (
    STATE_DIM,
    TRAINING_LAYOUT,
    canvases_to_video,
    canvas_clip,
    composite_training_canvas,
    control_step_for_video_frame,
    densify_training_actions_to_control_rate,
    future_action_control_offsets,
    latent_end_video_frames,
    latent_to_model,
    observed_video_frames_after,
    pack_bimanual_state,
    unpack_bimanual_actions,
    video_frame_for_control_step,
)


def _pose(value: float) -> np.ndarray:
    pose = np.full((7,), value, dtype=np.float32)
    pose[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return pose


def test_state_round_trip_keeps_quaternion_order() -> None:
    state = {
        "left_ee_pose": _pose(0.1),
        "left_ee_joint_state": np.array([0.25], dtype=np.float32),
        "right_ee_pose": _pose(-0.2),
        "right_ee_joint_state": np.array([0.75], dtype=np.float32),
    }
    packed = pack_bimanual_state(state)
    assert packed.shape == (STATE_DIM,)
    assert packed[3] == 1.0 and packed[7] == 0.25
    assert packed[11] == 1.0 and packed[15] == 0.75
    steps = unpack_bimanual_actions(packed[None, :])
    assert len(steps) == 1
    np.testing.assert_allclose(steps[0]["left_ee_pose"], state["left_ee_pose"])
    np.testing.assert_allclose(steps[0]["right_ee_joint_state"], state["right_ee_joint_state"])


def test_canvas_matches_training_placement() -> None:
    frames = {
        "observation.images.cam_high": np.full((480, 640, 3), 255, dtype=np.uint8),
        "observation.images.cam_left_wrist": np.zeros((480, 640, 3), dtype=np.uint8),
        "observation.images.cam_right_wrist": np.full((480, 640, 3), 128, dtype=np.uint8),
    }
    canvas = composite_training_canvas(frames)
    assert canvas.shape == (TRAINING_LAYOUT.height, TRAINING_LAYOUT.width, 3)
    assert canvas[96, 128, 0] == 255
    assert canvas[240, 32, 0] == 0
    assert canvas[240, 192, 0] == 128
    clip = canvas_clip(canvas)
    assert tuple(clip.shape) == (1, 3, 288, 256)
    assert float(clip.max()) <= 1.0


def test_history_interval_follows_causal_latent_groups() -> None:
    frames = observed_video_frames_after(0, 16)
    assert frames == list(range(1, 17))
    assert latent_end_video_frames(frames) == [4, 8, 12, 16]
    assert [control_step_for_video_frame(frame) for frame in frames] == [
        2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 20, 22, 23, 25, 27
    ]
    later = observed_video_frames_after(16, 32)
    assert later == list(range(17, 33))
    assert latent_end_video_frames(later) == [20, 24, 28, 32]
    assert control_step_for_video_frame(32) == 53


def test_history_interval_rejects_a_partial_latent_group() -> None:
    with pytest.raises(ValueError, match="complete causal latent groups"):
        observed_video_frames_after(0, 15)


def test_canvas_video_keeps_the_training_layout() -> None:
    canvas = np.zeros((TRAINING_LAYOUT.height, TRAINING_LAYOUT.width, 3), dtype=np.uint8)
    video = canvases_to_video([canvas, canvas])
    assert tuple(video.shape) == (1, 3, 2, TRAINING_LAYOUT.height, TRAINING_LAYOUT.width)


def test_single_frame_latent_layout() -> None:
    import torch

    latent = torch.zeros(1, 18, 16, 48)
    model = latent_to_model(latent)
    assert tuple(model.shape) == (1, 48, 1, 18, 16)


def _state_row(x: float, gripper: float = 1.0) -> np.ndarray:
    row = np.zeros((STATE_DIM,), dtype=np.float32)
    row[0] = x
    row[3] = 1.0
    row[7] = gripper
    row[8] = -x
    row[11] = 1.0
    row[15] = gripper
    return row


def test_future_action_offsets_follow_the_training_timebase() -> None:
    assert future_action_control_offsets(16) == [
        2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 20, 22, 23, 25, 27
    ]
    # After the first 27-step chunk the observation sits on 15 Hz frame 16.
    # The next mapped row is 28, so the first relative offset is 1, not 2.
    assert video_frame_for_control_step(27) == 16
    assert future_action_control_offsets(16, current_control_step=27) == [
        1, 3, 5, 6, 8, 10, 11, 13, 15, 16, 18, 20, 21, 23, 25, 26
    ]
    assert future_action_control_offsets(16, current_control_step=5) == [
        2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 20, 22, 23, 25, 27
    ]


def test_control_step_inverse_matches_the_15hz_grid() -> None:
    mapped = []
    for frame_id in range(0, 64):
        native = native_frame_index(
            frame_id, timebase_fps=15.0, source_fps=25.0, episode_length=10_000
        )
        mapped.append(native)
        assert video_frame_for_control_step(native) == frame_id
        assert native % 5 in (0, 2, 3)
    assert mapped[:18] == [0, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 20, 22, 23, 25, 27, 28]


def test_replan_rejects_control_steps_off_the_training_grid() -> None:
    with pytest.raises(ValueError, match="not a 15 Hz training row"):
        video_frame_for_control_step(1)
    with pytest.raises(ValueError, match="not a 15 Hz training row"):
        future_action_control_offsets(16, current_control_step=4)


def test_densify_places_training_actions_on_25hz_knots() -> None:
    current = _state_row(0.0)
    predicted = np.stack([_state_row(float(index + 1)) for index in range(16)], axis=0)
    dense = densify_training_actions_to_control_rate(predicted, current)
    offsets = future_action_control_offsets(16)
    assert dense.shape == (offsets[-1], STATE_DIM)
    np.testing.assert_allclose(dense[offsets[0] - 1], predicted[0])
    np.testing.assert_allclose(dense[offsets[-1] - 1], predicted[-1])
    # Step 1 sits halfway from the current pose to the first knot at step 2.
    np.testing.assert_allclose(dense[0, 0], 0.5)
    # Step 4 is halfway between knots at steps 3 and 5.
    np.testing.assert_allclose(dense[3, 0], 2.5)
    for pose in dense[:, 3:7]:
        np.testing.assert_allclose(np.linalg.norm(pose), 1.0, atol=1e-5)


def test_densify_uses_the_phase_of_the_current_control_step() -> None:
    current = _state_row(0.0)
    predicted = np.stack([_state_row(float(index + 1)) for index in range(16)], axis=0)
    dense = densify_training_actions_to_control_rate(
        predicted, current, current_control_step=27
    )
    offsets = future_action_control_offsets(16, current_control_step=27)
    assert dense.shape == (offsets[-1], STATE_DIM)
    assert dense.shape[0] == 26
    # The first knot is the next control step, so no interpolation gap.
    np.testing.assert_allclose(dense[0], predicted[0])
    np.testing.assert_allclose(dense[offsets[-1] - 1], predicted[-1])
    # Relative step 2 sits halfway between knots at relative steps 1 and 3.
    np.testing.assert_allclose(dense[1, 0], 1.5)
