from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def manifest_rows(manifest_path: str | Path, scene: str, root: str | Path) -> list[dict[str, str]]:
    root = Path(root)
    with Path(manifest_path).open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle, delimiter="\t") if row["scene"] == scene]
    if len(rows) < 3:
        raise ValueError(f"expected at least 3 manifest rows for {scene}, got {len(rows)}")
    rows.sort(key=lambda row: int(row["view_order"]))
    for row in rows:
        for key in ("image_path", "depth_path", "pose_path", "gt_mesh_path"):
            if row.get(key):
                path = Path(row[key])
                row[key] = str(path if path.is_absolute() else root / path)
    return rows


def stage_manifest_views(manifest_path: str | Path, scene: str, output_dir: str | Path, root: str | Path) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = manifest_rows(manifest_path, scene, root)
    for row in rows:
        src = Path(row["image_path"]).resolve()
        if not src.is_file():
            raise FileNotFoundError(src)
        dst = output / f"{int(row['view_order']):03d}_{src.name}"
        if not dst.exists():
            os.symlink(src, dst)
    (output / "manifest_rows.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    return output


def evaluation_depth_mask(rows: list[dict[str, str]], height: int, width: int) -> np.ndarray:
    from PIL import Image

    masks = []
    for row in rows:
        depth = np.asarray(Image.open(row["depth_path"]))
        valid = (depth > 0) & (depth != 65535)
        resized = Image.fromarray(valid.astype(np.uint8)).resize((width, height), resample=Image.Resampling.NEAREST)
        masks.append(np.asarray(resized, dtype=bool))
    return np.stack(masks)


def gt_camera_centers(rows: list[dict[str, str]]) -> np.ndarray:
    return np.stack([np.loadtxt(row["pose_path"], dtype=np.float64)[:3, 3] for row in rows])


def list_images(image_dir: str | Path) -> list[Path]:
    paths = sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise RuntimeError(f"no images found in {image_dir}")
    return paths
