"""Mixed-video latent sidecar resolution, validation, and bounded caching."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch

from open_wam.artifacts import load_tensor_artifact
from open_wam.configs import MixedVideoDataConfig

from .mixed_video_catalog_contracts import MixedVideoStreamRecord
from open_wam.artifacts.resolver import ArtifactResolver


__all__ = [
    "MixedVideoLatentRepository",
    "MixedVideoLatentSidecar",
    "load_mixed_video_latent_sidecar",
    "load_mixed_video_latent_tensor",
    "mixed_video_latent_cache_key",
    "resolve_mixed_video_latent_path",
]


@dataclass(frozen=True)
class MixedVideoLatentSidecar:
    """Video latent plus the condition record and frame ids stored beside it."""

    video: torch.Tensor
    condition: torch.Tensor | None
    frame_ids: tuple[int, ...]
    frame_id_timebase_fps: float | None
    source_fps: float | None


def resolve_mixed_video_latent_path(
    stream: MixedVideoStreamRecord,
    *,
    cache_dir: str | None,
    resolver: ArtifactResolver | None = None,
) -> Path:
    """Resolve one local or Hugging Face latent sidecar path."""

    if stream.latent_path is not None:
        if not stream.latent_path.exists() and not (resolver and resolver.contains(stream.latent_path)):
            raise FileNotFoundError(
                f"Missing mixed-video latent file for source={stream.source_id}, "
                f"episode={stream.episode_index}, "
                f"stream={stream.stream_key}: {stream.latent_path}"
            )
        return stream.latent_path
    if stream.repo_id is None or stream.latent_shard_relative_path is None:
        raise FileNotFoundError(
            "Mixed-video stream has neither latent_path nor HF latent shard "
            f"path: source={stream.source_id}, "
            f"episode={stream.episode_index}, stream={stream.stream_key}."
        )
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "huggingface_hub is required for remote mixed-video latent manifests."
        ) from exc
    return Path(
        hf_hub_download(
            repo_id=stream.repo_id,
            filename=stream.latent_shard_relative_path,
            repo_type="dataset",
            cache_dir=cache_dir,
        )
    )


def load_mixed_video_latent_tensor(
    path: Path,
    *,
    key: str,
    resolver: ArtifactResolver | None = None,
) -> torch.Tensor:
    """Return contiguous float32 CTHW, honoring an explicit payload axis order.

    Undeclared tensors retain the existing CTHW contract; axes are never guessed
    from their sizes. Pretraining encoders declare THWC in `latent_layout`.
    """

    with (resolver or ArtifactResolver()).materialize(path) as materialized:
        payload = load_tensor_artifact(materialized)
    return _cthw_latent(payload, key=key, path=path)


def _cthw_latent(payload: object, *, key: str, path: Path) -> torch.Tensor:
    """Return contiguous float32 CTHW from an already loaded artifact."""

    layout = "CTHW"
    if isinstance(payload, torch.Tensor):
        tensor = payload
    elif isinstance(payload, dict) and key in payload:
        tensor = payload[key]
        layout = payload.get("latent_layout", "CTHW")
    else:
        raise ValueError(
            f"Expected latent tensor or key {key!r} in latent payload at {path}."
        )
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
        raise ValueError(
            f"Expected a rank-four latent tensor at {path}, got {type(tensor)!r}."
        )
    if layout == "THWC":
        tensor = tensor.permute(3, 0, 1, 2)
    elif layout != "CTHW":
        raise ValueError(
            f"Unsupported latent_layout {layout!r} at {path}; expected CTHW or THWC."
        )
    return tensor.to(dtype=torch.float32).contiguous()


def load_mixed_video_latent_sidecar(
    path: Path,
    *,
    key: str,
    resolver: ArtifactResolver | None = None,
    with_supervision: bool = False,
) -> MixedVideoLatentSidecar:
    """Load one sidecar. Supervision fields are read only when requested."""

    with (resolver or ArtifactResolver()).materialize(path) as materialized:
        payload = load_tensor_artifact(materialized)
    video = _cthw_latent(payload, key=key, path=path)
    if not with_supervision or not isinstance(payload, dict):
        return MixedVideoLatentSidecar(
            video=video,
            condition=None,
            frame_ids=(),
            frame_id_timebase_fps=None,
            source_fps=None,
        )
    condition = None
    if "condition_latent" in payload:
        condition_tensor = payload["condition_latent"]
        if not isinstance(condition_tensor, torch.Tensor) or condition_tensor.ndim != 4:
            raise ValueError(f"condition_latent at {path} must be a rank-four tensor.")
        layout = payload.get("latent_layout", "CTHW")
        if layout == "THWC":
            condition_tensor = condition_tensor.permute(3, 0, 1, 2)
        elif layout != "CTHW":
            raise ValueError(f"Unsupported latent_layout {layout!r} at {path}; expected CTHW or THWC.")
        condition = condition_tensor.to(dtype=torch.float32).contiguous()
        if tuple(condition.shape) != tuple(video.shape):
            raise ValueError(
                f"condition_latent shape {tuple(condition.shape)} does not match latent {tuple(video.shape)} at {path}."
            )
    raw_ids = payload.get("frame_ids") or []
    source_fps = None
    raw_source = payload.get("raw_source")
    if isinstance(raw_source, dict) and raw_source.get("fps") is not None:
        source_fps = float(raw_source["fps"])
    elif payload.get("ori_fps") is not None:
        source_fps = float(payload["ori_fps"])
    timebase = payload.get("frame_id_timebase_fps")
    return MixedVideoLatentSidecar(
        video=video,
        condition=condition,
        frame_ids=tuple(int(value) for value in raw_ids),
        frame_id_timebase_fps=None if timebase is None else float(timebase),
        source_fps=source_fps,
    )


def mixed_video_latent_cache_key(
    stream: MixedVideoStreamRecord,
) -> str:
    """Return the stable physical-sidecar component of a cache key."""

    if stream.latent_path is not None:
        return str(stream.latent_path)
    return f"{stream.repo_id}:{stream.latent_shard_relative_path}"


class MixedVideoLatentRepository:
    """Bounded latent-sidecar access for one mixed-video data config."""

    def __init__(self, data_config: MixedVideoDataConfig) -> None:
        self.data_config = data_config
        self.resolver = ArtifactResolver(data_config.artifact_cache)
        self.cache: OrderedDict[
            tuple[str, str, str, bool],
            MixedVideoLatentSidecar,
        ] = OrderedDict()

    @property
    def cache_capacity(self) -> int:
        return max(
            1,
            int(self.data_config.episode_cache_size)
            * max(1, len(self.data_config.camera_names)),
        )

    def load(self, stream: MixedVideoStreamRecord) -> torch.Tensor:
        """Load one stream's video latent and update its LRU position."""

        return self.load_sidecar(stream, with_supervision=False).video

    def load_sidecar(
        self,
        stream: MixedVideoStreamRecord,
        *,
        with_supervision: bool,
    ) -> MixedVideoLatentSidecar:
        """Load video latents, and condition/frame ids when supervision is requested."""

        cache_key = (
            stream.source_id,
            mixed_video_latent_cache_key(stream),
            stream.latent_key,
            bool(with_supervision),
        )
        if cache_key in self.cache:
            self.cache.move_to_end(cache_key)
            return self.cache[cache_key]
        path = resolve_mixed_video_latent_path(
            stream,
            cache_dir=self.data_config.cache_dir,
            resolver=self.resolver,
        )
        sidecar = load_mixed_video_latent_sidecar(
            path,
            key=stream.latent_key,
            resolver=self.resolver,
            with_supervision=with_supervision,
        )
        self.cache[cache_key] = sidecar
        while len(self.cache) > self.cache_capacity:
            self.cache.popitem(last=False)
        return sidecar
