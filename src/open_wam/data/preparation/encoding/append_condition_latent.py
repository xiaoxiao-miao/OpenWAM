"""Append one-frame condition latents onto existing latent payloads.

The stored ``latent`` and ``frame_ids`` stay as they were written. Each
condition slot is encoded from the single source frame named by
``frame_ids[boundary]`` at offset -1. Single-view frames are letterboxed
with the payload's canvas. Multi-view frames are the composited canvas,
not one latent per camera.

This does not re-encode the trajectory and has no overwrite mode. A payload
that already carries a matching condition record is left untouched. A
payload whose condition metadata disagrees is refused.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from open_wam.data.condition_alignment import (
    CONDITION_SOURCE_FRAME_OFFSET,
    CONDITION_SOURCE_FRAME_POLICY,
    condition_source_frame_indices,
)
from open_wam.data.preparation.frames import decode_video, fit_frames
from open_wam.data.preparation.multiview.layout import Layout, Placement, render_frame
from open_wam.data.preparation.storage import LocalStore
from open_wam.data.preparation.video_sources import load_repo

__all__ = [
    "condition_frame_ids_for_payload",
    "install_condition_latent",
    "main",
    "save_payload_atomic",
]


def condition_frame_ids_for_payload(payload: dict[str, Any]) -> list[int]:
    """Frame numbers to encode, one per existing latent frame."""

    frame_ids = _frame_ids(payload)
    latent = _require_latent(payload)
    return condition_source_frame_indices(
        frame_ids=frame_ids,
        latent_num_frames=int(latent.shape[0]),
        source_frame_offset=CONDITION_SOURCE_FRAME_OFFSET,
    )


def install_condition_latent(payload: dict[str, Any], condition_thwc: torch.Tensor) -> dict[str, Any]:
    """Return a payload copy that adds the condition record and keeps the trajectory."""

    latent = _require_latent(payload)
    frame_ids = _frame_ids(payload)
    if condition_thwc.ndim != 4 or tuple(condition_thwc.shape) != tuple(latent.shape):
        raise ValueError(
            f"condition_latent shape {tuple(condition_thwc.shape)} must match latent {tuple(latent.shape)}."
        )
    layout = payload.get("latent_layout", "THWC")
    if layout != "THWC":
        raise ValueError(f"Expected latent_layout THWC, got {layout!r}.")
    updated = dict(payload)
    updated["condition_latent"] = condition_thwc.to(dtype=latent.dtype).contiguous()
    updated["condition_source_frame_offset"] = CONDITION_SOURCE_FRAME_OFFSET
    updated["condition_source_frame_policy"] = CONDITION_SOURCE_FRAME_POLICY
    if updated["latent"] is not latent or _frame_ids(updated) != frame_ids:
        raise RuntimeError("Refusing to write a payload whose latent or frame_ids changed.")
    return updated


def save_payload_atomic(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-root", type=Path, default=None)
    parser.add_argument("--latent-path", action="append", default=[], type=Path)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--vae", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Encode the condition frames and write them back. Without this flag nothing is encoded or saved.",
    )
    args = parser.parse_args(argv)
    files = list(_iter_latent_files(args.latent_root, args.latent_path))
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        raise SystemExit("No latent .pth files were selected.")
    if args.write and args.vae is None:
        raise SystemExit("--write requires --vae. Encoding is skipped unless --write is set.")

    vae = _load_vae(args.vae, args.device, args.dtype) if args.write else None
    repos: dict[str, Any] = {}
    for path in files:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise TypeError(f"{path} is not a latent payload dict.")
        frame_ids = condition_frame_ids_for_payload(payload)
        if _condition_already_present(payload):
            print(f"skip {path} condition_latent already matches")
            continue
        if not args.write:
            print(f"dry-run {path} frames={frame_ids[0]}..{frame_ids[-1]} count={len(frame_ids)}")
            continue
        canvases = _canvases_for_payload(payload, frame_ids, dataset_root=args.dataset_root, repos=repos)
        condition = _encode_one_frame_at_a_time(
            vae,
            canvases,
            normalize=bool(payload.get("latents_normalized", True)),
        )
        latent_before = payload["latent"].detach().cpu().clone()
        ids_before = _frame_ids(payload)
        updated = install_condition_latent(payload, condition)
        save_payload_atomic(updated, path)
        reloaded = torch.load(path, map_location="cpu", weights_only=False)
        if not torch.equal(reloaded["latent"].cpu(), latent_before):
            raise RuntimeError(f"{path} latent changed while appending condition_latent.")
        if _frame_ids(reloaded) != ids_before:
            raise RuntimeError(f"{path} frame_ids changed while appending condition_latent.")
        print(f"wrote {path} condition_latent {tuple(reloaded['condition_latent'].shape)}")
    return 0


def _iter_latent_files(root: Path | None, paths: list[Path]) -> list[Path]:
    selected = [path.expanduser() for path in paths]
    if root is not None:
        base = root.expanduser()
        if not base.exists():
            raise FileNotFoundError(base)
        selected.extend(path for path in sorted(base.rglob("*.pth")) if not path.name.endswith(".tmp"))
    if not selected:
        raise SystemExit("Pass --latent-root or at least one --latent-path.")
    missing = [path for path in selected if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    return selected


def _condition_already_present(payload: dict[str, Any]) -> bool:
    if "condition_latent" not in payload:
        return False
    offset = int(payload.get("condition_source_frame_offset", 0))
    policy = str(payload.get("condition_source_frame_policy", ""))
    if offset != CONDITION_SOURCE_FRAME_OFFSET or policy != CONDITION_SOURCE_FRAME_POLICY:
        raise ValueError(
            "Existing condition metadata is not offset=-1 / next_latent_source_offset. "
            "Refusing to replace it."
        )
    condition = payload["condition_latent"]
    latent = _require_latent(payload)
    if not isinstance(condition, torch.Tensor) or tuple(condition.shape) != tuple(latent.shape):
        raise ValueError("Existing condition_latent does not match latent. Refusing to replace it.")
    return True


def _canvases_for_payload(
    payload: dict[str, Any],
    frame_ids: list[int],
    *,
    dataset_root: Path | None,
    repos: dict[str, Any],
) -> torch.Tensor:
    if "layout" in payload and "source_objects" in payload:
        return _multiview_canvases(payload, frame_ids)
    if dataset_root is None:
        raise ValueError("Single-view payloads require --dataset-root so the packed clip can be decoded.")
    return _single_view_canvases(payload, frame_ids, dataset_root=dataset_root, repos=repos)


def _single_view_canvases(
    payload: dict[str, Any],
    frame_ids: list[int],
    *,
    dataset_root: Path,
    repos: dict[str, Any],
) -> torch.Tensor:
    root = str(dataset_root.expanduser())
    repo = repos.get(root)
    if repo is None:
        repo = load_repo(LocalStore(), root)
        repos[root] = repo
    camera = str(payload["camera"])
    episode = int(payload["episode_index"])
    clip = repo.clip_of(episode, camera)
    decoded = decode_video(
        LocalStore().read_bytes(clip.path),
        clip,
        target_fps=None,
        declared_fps=float(payload.get("ori_fps") or repo.fps),
    )
    index_of = {int(source_id): position for position, source_id in enumerate(decoded.source_ids)}
    selected = []
    for frame_id in frame_ids:
        try:
            selected.append(decoded.frames[index_of[int(frame_id)]])
        except KeyError:
            raise KeyError(
                f"Episode {episode} camera {camera} has no decoded source frame {frame_id}."
            ) from None
    fitted = fit_frames(
        np.stack(selected, axis=0),
        int(payload["video_height"]),
        int(payload["video_width"]),
        str(payload.get("fit_mode") or "letterbox_pad"),
    )
    return fitted.contiguous()


def _multiview_canvases(payload: dict[str, Any], frame_ids: list[int]) -> torch.Tensor:
    from open_wam.data.preparation.multiview.sources import RangeReader, VideoCursor

    layout = _layout_from_payload(payload["layout"])
    if int(payload["video_height"]) != layout.height or int(payload["video_width"]) != layout.width:
        raise ValueError(
            f"Payload canvas {payload['video_height']}x{payload['video_width']} "
            f"does not match layout {layout.height}x{layout.width}."
        )
    timebase = payload.get("frame_id_timebase_fps")
    if timebase is None:
        raise ValueError("Multi-view payload is missing frame_id_timebase_fps.")
    cursors = {}
    try:
        for camera in payload["source_cameras"]:
            info = payload["source_objects"][camera]
            source_fps = float(info["source_fps"])
            start = float(info["clip_start"])
            stop = float(info["clip_stop"])
            expected = int(round((stop - start) * source_fps))
            reader = RangeReader(None, str(info["uri"]))
            cursors[camera] = VideoCursor(reader, source_fps, expected, start, stop)
        canvases = []
        previous = None
        for frame_id in frame_ids:
            if previous is not None and int(frame_id) < previous:
                raise ValueError("Condition frame ids must be non-decreasing for a forward video cursor.")
            previous = int(frame_id)
            moment = float(frame_id) / float(timebase)
            frames = {camera: cursor.at(moment) for camera, cursor in cursors.items()}
            canvas = render_frame(frames, layout)
            canvases.append(torch.from_numpy(canvas).permute(2, 0, 1).float().div_(255.0))
    finally:
        for cursor in cursors.values():
            cursor.close()
    return torch.stack(canvases, dim=0).contiguous()


def _layout_from_payload(raw: dict[str, Any]) -> Layout:
    placements = tuple(Placement(**dict(item)) for item in raw["placements"])
    return Layout(
        width=int(raw["width"]),
        height=int(raw["height"]),
        kind=str(raw["kind"]),
        placements=placements,
    )


def _encode_one_frame_at_a_time(vae: Any, canvases: torch.Tensor, *, normalize: bool) -> torch.Tensor:
    from open_wam.models.visual_tower.vae_encoding import encode_clip

    pieces = []
    for index in range(int(canvases.shape[0])):
        piece = encode_clip(vae, canvases[index : index + 1], normalize=normalize)
        if int(piece.shape[0]) != 1:
            raise RuntimeError(f"One RGB frame produced {int(piece.shape[0])} latent frames.")
        pieces.append(piece.cpu())
    return torch.cat(pieces, dim=0).contiguous()


def _load_vae(path: Path, device_name: str, dtype_name: str):
    from open_wam.data.preparation.encoding.payload import DTYPES
    from open_wam.models.visual_tower.vae_encoding import load_vae

    device = torch.device(device_name)
    return load_vae(str(path), device, DTYPES[dtype_name])


def _require_latent(payload: dict[str, Any]) -> torch.Tensor:
    latent = payload.get("latent")
    if not isinstance(latent, torch.Tensor) or latent.ndim != 4:
        raise ValueError("Payload latent must be a rank-four tensor.")
    return latent


def _frame_ids(payload: dict[str, Any]) -> list[int]:
    raw = payload.get("frame_ids")
    if raw is None:
        raise ValueError("Payload is missing frame_ids.")
    return [int(value) for value in list(raw)]


if __name__ == "__main__":
    raise SystemExit(main())
