from __future__ import annotations

from pathlib import Path

import torch

from open_wam.configs import load_experiment_config
from open_wam.configs.enums import CheckpointMode
from open_wam.training.checkpoints import CheckpointManager

REPO_ROOT = Path(__file__).resolve().parents[1]


def _manager(tmp_path: Path) -> CheckpointManager:
    config = load_experiment_config(
        REPO_ROOT / "configs/examples/public_tiny_synthetic_contract.yaml"
    )
    return CheckpointManager(
        root_dir=tmp_path / "checkpoints",
        config=config,
        checkpoint_mode=CheckpointMode.MODEL_ONLY,
    )


def test_weight_initialization_remaps_video_blocks_and_skips_shape_mismatches(
    tmp_path: Path,
) -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.policy_variant = torch.nn.Module()
            self.policy_variant.packed_block_stack = torch.nn.Module()
            video_block = torch.nn.Linear(4, 4)
            torch.nn.init.zeros_(video_block.weight)
            torch.nn.init.zeros_(video_block.bias)
            packed = torch.nn.Module()
            packed.video_block = video_block
            self.policy_variant.packed_block_stack.packed_blocks = torch.nn.ModuleList(
                [packed]
            )
            self.visual_tower = torch.nn.Module()
            self.visual_tower.core = torch.nn.Module()
            self.visual_tower.core.proj_out = torch.nn.Linear(4, 4, bias=False)
            torch.nn.init.zeros_(self.visual_tower.core.proj_out.weight)
            self.visual_tower.core.action_proj_out = torch.nn.Linear(4, 16, bias=False)
            torch.nn.init.ones_(self.visual_tower.core.action_proj_out.weight)

    model = Model()
    checkpoint_path = tmp_path / "model_state.pt"
    torch.save(
        {
            "model_state_dict": {
                "visual_tower.core.blocks.0.weight": torch.full((4, 4), 3.0),
                "visual_tower.core.blocks.0.bias": torch.full((4,), 1.0),
                "visual_tower.core.proj_out.weight": torch.full((4, 4), 2.0),
                "visual_tower.core.action_proj_out.weight": torch.full((1, 4), 9.0),
            }
        },
        checkpoint_path,
    )

    _manager(tmp_path).initialize_weights(path=checkpoint_path, model=model)

    video_block = model.policy_variant.packed_block_stack.packed_blocks[0].video_block
    torch.testing.assert_close(video_block.weight, torch.full((4, 4), 3.0))
    torch.testing.assert_close(video_block.bias, torch.full((4,), 1.0))
    torch.testing.assert_close(
        model.visual_tower.core.proj_out.weight, torch.full((4, 4), 2.0)
    )
    torch.testing.assert_close(
        model.visual_tower.core.action_proj_out.weight, torch.ones((16, 4))
    )
