"""Condition append and mixed-video action alignment for RoboDojo latents."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from open_wam.configs import (
    ActionSchemaConfig,
    BatchingConfig,
    CausalPrefixSuffixBucketConfig,
    MixedVideoDataConfig,
    MixedVideoSourceConfig,
    SampleConstructionConfig,
)
from open_wam.configs.loader import load_experiment_config
from open_wam.data.condition_alignment import (
    align_latent_window_supervision,
    condition_source_frame_indices,
    native_frame_index,
)
from open_wam.data.lerobot_v3_action_table import LeRobotV3ActionTable
from open_wam.data.mixed_video import MixedVideoLatentWindowDataset
from open_wam.data.mixed_video_catalog_assembly import load_mixed_video_catalog
from open_wam.data.preparation.build_manifest import write_csv
from open_wam.data.preparation.encoding.append_condition_latent import (
    install_condition_latent,
    main,
)


def test_condition_source_uses_offset_minus_one() -> None:
    indices = condition_source_frame_indices(
        frame_ids=list(range(10, 25)),
        latent_num_frames=4,
        source_frame_offset=-1,
    )
    assert indices == [10, 14, 18, 22]


def test_native_frame_index_keeps_recorded_ids_and_converts_timebase() -> None:
    assert native_frame_index(7, timebase_fps=None, source_fps=25.0, episode_length=100) == 7
    assert native_frame_index(1, timebase_fps=15.0, source_fps=25.0, episode_length=100) == 2
    assert native_frame_index(0, timebase_fps=15.0, source_fps=25.0, episode_length=100) == 0


def test_install_condition_latent_leaves_trajectory_unchanged(tmp_path: Path) -> None:
    latent = torch.arange(2 * 2 * 2 * 4, dtype=torch.float16).reshape(2, 2, 2, 4)
    frame_ids = [0, 2, 4, 5, 7]
    payload = {
        "latent": latent,
        "latent_layout": "THWC",
        "frame_ids": frame_ids,
        "episode_index": 3,
    }
    condition = torch.ones_like(latent)
    path = tmp_path / "episode.pth"
    torch.save(payload, path)
    updated = install_condition_latent(payload, condition.float())
    torch.save(updated, path)
    reloaded = torch.load(path, map_location="cpu", weights_only=False)
    assert torch.equal(reloaded["latent"], latent)
    assert reloaded["frame_ids"] == frame_ids
    assert reloaded["condition_source_frame_offset"] == -1
    assert reloaded["condition_source_frame_policy"] == "next_latent_source_offset"
    assert tuple(reloaded["condition_latent"].shape) == tuple(latent.shape)
    assert reloaded["condition_latent"].dtype == latent.dtype


def test_dry_run_does_not_encode_or_modify_the_payload(tmp_path: Path) -> None:
    latent = torch.zeros(2, 1, 1, 4, dtype=torch.float16)
    path = tmp_path / "episode.pth"
    torch.save(
        {"latent": latent.clone(), "latent_layout": "THWC", "frame_ids": [0, 1, 2, 3, 4]},
        path,
    )
    before = path.read_bytes()
    assert main(["--latent-path", str(path)]) == 0
    assert path.read_bytes() == before
    reloaded = torch.load(path, map_location="cpu", weights_only=False)
    assert "condition_latent" not in reloaded
    assert torch.equal(reloaded["latent"], latent)


def test_action_rows_follow_frame_ids_and_keep_width() -> None:
    frame_ids = [10, 11, 12, 13, 14]
    actions = torch.arange(15 * 16, dtype=torch.float32).reshape(15, 16)
    states = actions + 100
    aligned = align_latent_window_supervision(
        frame_ids=frame_ids,
        latent_indices=[0, 1],
        latent_num_frames=2,
        actions_per_latent=4,
        action_rows=actions,
        state_rows=states,
        timebase_fps=None,
        source_fps=25.0,
        state_horizon=1,
    )
    assert aligned["actions"].shape == (8, 16)
    assert torch.equal(aligned["action_mask"][:3], torch.zeros(3, 16))
    assert torch.equal(aligned["actions"][3], actions[10])
    assert torch.equal(aligned["actions"][4:], actions[11:15])
    assert torch.equal(aligned["state"][0], states[10])
    assert torch.equal(aligned["proprio_context_frames"][0], states[10])
    assert torch.equal(aligned["proprio_context_frames"][1], states[14])


def test_mixed_video_sample_carries_condition_and_table_rows(tmp_path: Path) -> None:
    frame_ids = [10, 11, 12, 13, 14]
    latent = torch.arange(2 * 4 * 4 * 48, dtype=torch.float16).reshape(2, 4, 4, 48)
    condition = latent + 1
    latent_path = tmp_path / "latent.pth"
    torch.save(
        {
            "latent": latent,
            "latent_layout": "THWC",
            "condition_latent": condition,
            "condition_source_frame_offset": -1,
            "condition_source_frame_policy": "next_latent_source_offset",
            "frame_ids": frame_ids,
        },
        latent_path,
    )
    table_root = tmp_path / "table"
    _write_action_table(table_root, length=15)
    manifest = tmp_path / "manifest.csv"
    write_csv(
        manifest,
        [dict(episode_index=0, clip_id="0", length_frames=2, latent_path=str(latent_path))],
    )
    data = _supervised_config(manifest, table_root)
    dataset = _dataset(data)
    sample = dataset[0]
    assert sample.video_latents.shape[1] == 2
    assert sample.condition_latents is not None
    assert sample.condition_latents.shape == sample.video_latents.shape
    assert not torch.equal(sample.condition_latents, sample.video_latents)
    assert sample.actions.shape == (8, 16)
    assert float(sample.actions[3, 0]) == 10.0
    assert float(sample.actions[4, 0]) == 11.0
    assert float(sample.state[0, 0]) == 110.0
    assert sample.proprio_context_frames is not None
    assert sample.proprio_context_frames.shape == (2, 16)
    loaded = LeRobotV3ActionTable(str(table_root)).episode(0)
    assert loaded[0].shape == (15, 16)


def test_uniform_segment_sample_keeps_the_whole_clip_and_raw_actions(tmp_path: Path) -> None:
    latent_frames = 5
    frame_ids = list(range(1 + 4 * (latent_frames - 1)))
    latent = torch.arange(latent_frames * 2 * 2 * 4, dtype=torch.float16).reshape(latent_frames, 2, 2, 4)
    latent_path = tmp_path / "latent.pth"
    torch.save(
        {
            "latent": latent,
            "latent_layout": "THWC",
            "condition_latent": latent + 3,
            "condition_source_frame_offset": -1,
            "condition_source_frame_policy": "next_latent_source_offset",
            "frame_ids": frame_ids,
            "frame_id_timebase_fps": 15.0,
            "raw_source": {"fps": 25.0},
        },
        latent_path,
    )
    table_root = tmp_path / "table"
    _write_action_table(table_root, length=40)
    manifest = tmp_path / "manifest.csv"
    write_csv(
        manifest,
        [dict(episode_index=0, clip_id="0", length_frames=latent_frames, latent_path=str(latent_path))],
    )
    data = MixedVideoDataConfig(
        video_sources=(
            MixedVideoSourceConfig(
                source_id="custom",
                manifest_csv=str(manifest),
                source_format="latent",
                latent_key="latent",
            ),
        ),
        num_frames=4,
        num_workers=0,
        target_observation_fps=None,
        action_table_root=str(table_root),
        action_schema=ActionSchemaConfig(action_dim=16, action_horizon=16, state_dim=16, state_horizon=1),
        sample_construction=SampleConstructionConfig(
            mode="uniform_segment",
            num_frames=4,
            action_horizon=16,
            state_horizon=1,
            chunk_size=4,
            window_size=64,
            randomize_geometry=True,
            randomize_segment_length=False,
            randomize_segment_start=False,
            require_full_segment=True,
        ),
        batching=BatchingConfig(mode="bucket"),
    )
    dataset = _dataset(data)
    assert len(dataset) == 1
    sample = dataset[0]
    assert sample.video_latents.shape[1] == latent_frames
    assert sample.condition_latents is not None
    assert sample.condition_latents.shape == sample.video_latents.shape
    assert sample.actions.shape == (latent_frames * 4, 16)
    assert sample.state.shape == (1, 16)
    assert sample.proprio_context_frames is not None
    assert sample.proprio_context_frames.shape == (latent_frames, 16)
    # Canvas index 1 is 15fps; the nearest 25fps row is 2, whose stored value is 2.
    assert float(sample.actions[4, 0]) == 2.0
    assert sample.metadata["segment_length_frames"] == latent_frames
    assert 1 <= sample.metadata["sampled_chunk_size"] <= 4
    assert 4 <= sample.metadata["sampled_window_size"] <= 64
    assert sample.metadata["window_sampling_mode"] == "uniform_segment"


def test_missing_condition_latent_is_rejected(tmp_path: Path) -> None:
    latent_path = tmp_path / "latent.pth"
    torch.save(
        {
            "latent": torch.zeros(2, 1, 1, 4),
            "latent_layout": "THWC",
            "frame_ids": [0, 1, 2, 3, 4],
        },
        latent_path,
    )
    table_root = tmp_path / "table"
    _write_action_table(table_root, length=5)
    manifest = tmp_path / "manifest.csv"
    write_csv(
        manifest,
        [dict(episode_index=0, clip_id="0", length_frames=2, latent_path=str(latent_path))],
    )
    dataset = _dataset(_supervised_config(manifest, table_root))
    with pytest.raises(ValueError, match="condition_latent"):
        dataset[0]


def test_video_only_mixed_video_still_rejects_action_horizons(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    write_csv(manifest, [dict(episode_index=0, clip_id="0", length_frames=2)])
    source = MixedVideoSourceConfig(source_id="custom", manifest_csv=str(manifest), source_format="latent")
    with pytest.raises(ValueError, match="action_table_root"):
        MixedVideoDataConfig(
            video_sources=(source,),
            num_frames=2,
            action_schema=ActionSchemaConfig(action_dim=16, action_horizon=8, state_dim=16, state_horizon=1),
            sample_construction=SampleConstructionConfig(num_frames=2, action_horizon=8, state_horizon=1),
        )


def test_vta_config_keeps_raw_sixteen_wide_actions() -> None:
    path = Path("/openwam/ws/outputs/configs/ee-v30/mixed-fulltext-vta.yaml")
    if not path.is_file():
        pytest.skip("VTA config is not in this workspace")
    config = load_experiment_config(path)
    assert config.data.action_table_root.endswith("RoboDojo_ee_lerobot_v30_video")
    assert config.data.action_schema.action_dim == 16
    assert config.data.action_schema.state_dim == 16
    assert config.data.action_schema.action_horizon == 16
    assert config.data.action_schema.state_horizon == 1
    assert config.data.action_target.representation.value == "raw"
    assert config.data.action_target.state_encoding.value == "identity"
    assert config.action_decoder.action_dim == 16
    assert config.action_decoder.action_horizon == 16


def _supervised_config(manifest: Path, table_root: Path) -> MixedVideoDataConfig:
    return MixedVideoDataConfig(
        video_sources=(
            MixedVideoSourceConfig(
                source_id="custom",
                manifest_csv=str(manifest),
                source_format="latent",
                latent_key="latent",
            ),
        ),
        num_frames=2,
        sample_stride=2,
        num_workers=0,
        target_observation_fps=None,
        action_table_root=str(table_root),
        action_schema=ActionSchemaConfig(action_dim=16, action_horizon=8, state_dim=16, state_horizon=1),
        sample_construction=SampleConstructionConfig(
            mode="causal_prefix_suffix",
            num_frames=2,
            action_horizon=8,
            state_horizon=1,
            causal_prefix_suffix_buckets=(CausalPrefixSuffixBucketConfig(1, 1),),
        ),
    )


def _dataset(data: MixedVideoDataConfig) -> MixedVideoLatentWindowDataset:
    catalog = load_mixed_video_catalog(data)
    return MixedVideoLatentWindowDataset(
        data,
        catalog=catalog,
        split="val",
        episode_keys=tuple(episode.key for episode in catalog.episodes),
    )


def _write_action_table(root: Path, *, length: int) -> None:
    meta_dir = root / "meta" / "episodes" / "chunk-000"
    data_dir = root / "data" / "chunk-000"
    meta_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": [0],
                "length": [length],
                "data/chunk_index": [0],
                "data/file_index": [0],
            }
        ),
        meta_dir / "file-000.parquet",
    )
    vector = pa.list_(pa.float32(), 16)
    actions = [[float(frame)] * 16 for frame in range(length)]
    states = [[float(100 + frame)] * 16 for frame in range(length)]
    pq.write_table(
        pa.table(
            {
                "episode_index": [0] * length,
                "frame_index": list(range(length)),
                "action": pa.array(actions, type=vector),
                "observation.state": pa.array(states, type=vector),
            }
        ),
        data_dir / "file-000.parquet",
    )
