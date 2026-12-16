"""Generate deterministic 49-view manifests from downloaded datasets."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np

SEVEN_SCENES = ("chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs")
REPLICA_SCENES = ("office0", "office1", "office2", "office3", "office4", "room0", "room1", "room2")


def _select_49(indices: list[int]) -> list[int]:
    if len(indices) < 49:
        raise ValueError(f"expected at least 49 frames, got {len(indices)}")
    values = list(indices)
    random.Random(42).shuffle(values)
    return sorted(values[:49])


def _relative(path: Path, root: Path) -> str:
    path = Path(path).resolve()
    root = Path(root).resolve()
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _write_tsv(path: str | Path, rows: list[dict[str, object]], fields: tuple[str, ...]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare_7scenes_manifest(
    raw_root: str | Path,
    output: str | Path,
    root: str | Path,
    scenes: list[str] | tuple[str, ...] | None = None,
) -> dict:
    raw_root, root = Path(raw_root), Path(root)
    selected_scenes = list(scenes) if scenes is not None else list(SEVEN_SCENES)
    rows: list[dict[str, object]] = []
    for scene in selected_scenes:
        sequence = "seq-02" if scene == "stairs" else "seq-01"
        scene_dir = raw_root / scene / sequence
        pose_files = sorted(scene_dir.glob("frame-*.pose.txt"))
        if len(pose_files) < 49:
            raise ValueError(f"{scene}/{sequence}: expected at least 49 pose files, got {len(pose_files)}")
        pose_by_frame = {int(pose.name.split("-", 1)[1].split(".", 1)[0]): pose for pose in pose_files}
        for order, frame_index in enumerate(_select_49(sorted(pose_by_frame))):
            pose = pose_by_frame[frame_index]
            image = scene_dir / f"frame-{frame_index:06d}.color.png"
            depth = scene_dir / f"frame-{frame_index:06d}.depth.png"
            if not image.is_file():
                raise FileNotFoundError(image)
            if not depth.is_file():
                raise FileNotFoundError(depth)
            rows.append({
                "scene": scene,
                "sequence": sequence,
                "view_order": order,
                "frame_index": frame_index,
                "image_path": _relative(image, root),
                "depth_path": _relative(depth, root),
                "pose_path": _relative(pose, root),
            })
    fields = ("scene", "sequence", "view_order", "frame_index", "image_path", "depth_path", "pose_path")
    _write_tsv(output, rows, fields)
    return {"dataset": "7-Scenes", "manifest": str(output), "rows": len(rows), "scenes": selected_scenes}


def prepare_replica_manifest(
    raw_root: str | Path,
    gt_mesh_root: str | Path,
    processed_root: str | Path,
    output: str | Path,
    root: str | Path,
    scenes: list[str] | tuple[str, ...] | None = None,
) -> dict:
    raw_root, gt_mesh_root, processed_root, root = Path(raw_root), Path(gt_mesh_root), Path(processed_root), Path(root)
    selected_scenes = list(scenes) if scenes is not None else list(REPLICA_SCENES)
    rows: list[dict[str, object]] = []
    for scene in selected_scenes:
        scene_dir = raw_root / scene
        poses = np.loadtxt(scene_dir / "traj.txt").reshape(-1, 4, 4)
        if len(poses) < 49:
            raise ValueError(f"{scene}: expected at least 49 poses, got {len(poses)}")
        for order, frame_index in enumerate(_select_49(list(range(len(poses))))):
            image = scene_dir / "results" / f"frame{frame_index:06d}.jpg"
            depth = scene_dir / "results" / f"depth{frame_index:06d}.png"
            if not image.is_file():
                raise FileNotFoundError(image)
            if not depth.is_file():
                raise FileNotFoundError(depth)
            pose = processed_root / scene / f"frame{frame_index:06d}.pose.txt"
            pose.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(pose, poses[frame_index])
            gt_mesh = gt_mesh_root / f"{scene}.ply"
            rows.append({
                "scene": scene,
                "sequence": "results",
                "view_order": order,
                "frame_index": frame_index,
                "image_path": _relative(image, root),
                "depth_path": _relative(depth, root),
                "pose_path": _relative(pose, root),
                "gt_mesh_path": _relative(gt_mesh, root),
            })
    fields = (
        "scene", "sequence", "view_order", "frame_index", "image_path", "depth_path", "pose_path", "gt_mesh_path"
    )
    _write_tsv(output, rows, fields)
    return {"dataset": "Replica", "manifest": str(output), "rows": len(rows), "scenes": selected_scenes}
