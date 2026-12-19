"""Episode action and state rows from a LeRobot v3.0 dataset root."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import torch

__all__ = ["LeRobotV3ActionTable"]

_ACTION_COLUMN = "action"
_STATE_COLUMN = "observation.state"


@dataclass(frozen=True)
class _EpisodeLocation:
    chunk_index: int
    file_index: int
    length: int


class LeRobotV3ActionTable:
    """Load ``action`` and ``observation.state`` for one episode at a time.

    Rows stay in the dataset's native frame order. Callers align them with
    latent ``frame_ids``; this reader does not resample or trim the vectors.
    """

    def __init__(self, root: str, *, cache_size: int = 8) -> None:
        self.root = Path(root).expanduser()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Action table root does not exist: {self.root}")
        self.cache_size = max(1, int(cache_size))
        self._locations: dict[int, _EpisodeLocation] | None = None
        self._cache: OrderedDict[int, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()

    def episode(self, episode_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(action, observation.state)`` with shape ``[length, dim]``."""

        episode_index = int(episode_index)
        cached = self._cache.get(episode_index)
        if cached is not None:
            self._cache.move_to_end(episode_index)
            return cached
        location = self._location(episode_index)
        path = (
            self.root
            / "data"
            / f"chunk-{location.chunk_index:03d}"
            / f"file-{location.file_index:03d}.parquet"
        )
        if not path.is_file():
            raise FileNotFoundError(f"Missing action table file for episode {episode_index}: {path}")
        table = pq.read_table(
            path,
            columns=["episode_index", "frame_index", _ACTION_COLUMN, _STATE_COLUMN],
            filters=[("episode_index", "=", episode_index)],
        )
        rows = table.to_pylist()
        if not rows:
            raise ValueError(f"Episode {episode_index} has no action rows in {path}.")
        rows.sort(key=lambda row: int(row["frame_index"]))
        frame_indices = [int(row["frame_index"]) for row in rows]
        if frame_indices != list(range(len(rows))):
            raise ValueError(
                f"Episode {episode_index} frame_index values are not 0..{len(rows) - 1}."
            )
        if location.length != len(rows):
            raise ValueError(
                f"Episode {episode_index} metadata length {location.length} "
                f"does not match {len(rows)} action rows."
            )
        actions = torch.tensor([list(row[_ACTION_COLUMN]) for row in rows], dtype=torch.float32)
        states = torch.tensor([list(row[_STATE_COLUMN]) for row in rows], dtype=torch.float32)
        if actions.ndim != 2 or states.ndim != 2 or actions.shape != states.shape:
            raise ValueError(
                f"Episode {episode_index} action/state shapes are {tuple(actions.shape)} "
                f"and {tuple(states.shape)}."
            )
        loaded = (actions.contiguous(), states.contiguous())
        self._cache[episode_index] = loaded
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return loaded

    def _location(self, episode_index: int) -> _EpisodeLocation:
        locations = self._episode_locations()
        try:
            return locations[episode_index]
        except KeyError:
            raise KeyError(f"Episode {episode_index} is not in {self.root / 'meta' / 'episodes'}.") from None

    def _episode_locations(self) -> dict[int, _EpisodeLocation]:
        if self._locations is not None:
            return self._locations
        paths = sorted((self.root / "meta" / "episodes").rglob("*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No episode parquet files under {self.root / 'meta' / 'episodes'}.")
        locations: dict[int, _EpisodeLocation] = {}
        for path in paths:
            table = pq.read_table(
                path,
                columns=[
                    "episode_index",
                    "length",
                    "data/chunk_index",
                    "data/file_index",
                ],
            )
            for row in table.to_pylist():
                episode_index = int(row["episode_index"])
                locations[episode_index] = _EpisodeLocation(
                    chunk_index=int(row["data/chunk_index"]),
                    file_index=int(row["data/file_index"]),
                    length=int(row["length"]),
                )
        self._locations = locations
        return locations
