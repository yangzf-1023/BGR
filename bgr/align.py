"""Evaluation-only Sim(3) alignment and ICP for DTU and mesh benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

from .datasets import evaluation_depth_mask, gt_camera_centers, manifest_rows


def finite_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return pts[np.isfinite(pts).all(axis=1)]


def load_ply_xyz(path: str | Path) -> np.ndarray:
    dtype_map = {
        "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
        "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
        "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
        "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    }
    path = Path(path)
    with path.open("rb") as f:
        if f.readline().decode("ascii", errors="replace").strip() != "ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt = None
        vertex_count = None
        props: list[tuple[str, str]] = []
        in_vertex = False
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"unterminated PLY header: {path}")
            line = raw.decode("ascii", errors="replace").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif len(parts) >= 3 and parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif in_vertex and len(parts) == 3 and parts[0] == "property":
                props.append((parts[2], parts[1]))
        if fmt is None or vertex_count is None:
            raise ValueError(f"missing PLY format or vertex count: {path}")
        names = [name for name, _ in props]
        try:
            xi, yi, zi = names.index("x"), names.index("y"), names.index("z")
        except ValueError as exc:
            raise ValueError(f"PLY lacks x/y/z properties: {path}") from exc
        if fmt == "ascii":
            arr = np.loadtxt(f, max_rows=vertex_count, usecols=(xi, yi, zi), dtype=np.float64)
            return np.asarray(arr, dtype=np.float64).reshape(-1, 3)
        if fmt != "binary_little_endian":
            raise ValueError(f"unsupported PLY format {fmt!r}: {path}")
        dtype = []
        for name, typ in props:
            if typ not in dtype_map:
                raise ValueError(f"unsupported PLY property type {typ!r}: {path}")
            dtype.append((name, dtype_map[typ]))
        vertices = np.fromfile(f, dtype=np.dtype(dtype), count=vertex_count)
    return np.column_stack([vertices["x"], vertices["y"], vertices["z"]]).astype(np.float64, copy=False)


def read_points(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() != ".ply":
        raise ValueError(f"unsupported point-cloud format: {path}")
    try:
        import open3d as o3d

        return finite_points(np.asarray(o3d.io.read_point_cloud(str(path)).points))
    except Exception:
        return finite_points(load_ply_xyz(path))


def deterministic_sample(points: np.ndarray, max_points: int | None) -> np.ndarray:
    pts = finite_points(points)
    if max_points is not None and max_points > 0 and len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points).round().astype(np.int64)
        pts = pts[idx]
    return pts


def voxel_downsample(points: np.ndarray, voxel: float | None) -> np.ndarray:
    pts = finite_points(points)
    if voxel is None or voxel <= 0 or len(pts) == 0:
        return pts
    keys = np.floor(pts / float(voxel)).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(first)]


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError((src.shape, dst.shape))
    if len(src) < 3:
        return 1.0, np.eye(3), np.zeros(3)
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    xs, ys = src - src_mean, dst - dst_mean
    u, singular, vt = np.linalg.svd((ys.T @ xs) / len(src))
    sign = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1.0
    rotation = u @ np.diag(sign) @ vt
    if with_scale:
        var_src = np.mean(np.sum(xs * xs, axis=1))
        scale = float(np.sum(singular * sign) / max(var_src, 1e-12))
    else:
        scale = 1.0
    translation = dst_mean - scale * (rotation @ src_mean)
    return scale, rotation, translation


def apply_similarity(points: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return scale * (np.asarray(points, dtype=np.float64) @ np.asarray(rotation, dtype=np.float64).T) + np.asarray(
        translation, dtype=np.float64
    ).reshape(1, 3)


def compose_similarity(
    s2: float, r2: np.ndarray, t2: np.ndarray, s1: float, r1: np.ndarray, t1: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    return float(s2 * s1), r2 @ r1, s2 * (r2 @ np.asarray(t1).reshape(3)) + np.asarray(t2).reshape(3)


def nearest_neighbors(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        dist, idx = cKDTree(dst).query(src, k=1, workers=-1)
    except TypeError:
        dist, idx = cKDTree(dst).query(src, k=1)
    return np.asarray(dist, dtype=np.float64), np.asarray(idx, dtype=np.int64)


def icp_refine(
    src: np.ndarray,
    dst: np.ndarray,
    iterations: int = 30,
    trim_fraction: float = 0.9,
    max_correspondence: float | None = None,
    with_scale: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, Any]]:
    current = finite_points(src)
    dst = finite_points(dst)
    total_s, total_r, total_t = 1.0, np.eye(3), np.zeros(3)
    history = []
    prev = np.inf
    for it in range(max(0, int(iterations))):
        dist, idx = nearest_neighbors(current, dst)
        keep = np.isfinite(dist)
        if max_correspondence is not None and max_correspondence > 0:
            keep &= dist <= max_correspondence
        if 0 < trim_fraction < 1 and np.any(keep):
            cutoff = np.quantile(dist[keep], trim_fraction)
            keep &= dist <= cutoff
        if int(keep.sum()) < 3:
            break
        ds, dr, dt = umeyama(current[keep], dst[idx[keep]], with_scale=with_scale)
        current = apply_similarity(current, ds, dr, dt)
        total_s, total_r, total_t = compose_similarity(ds, dr, dt, total_s, total_r, total_t)
        mean = float(dist[keep].mean())
        median = float(np.median(dist[keep]))
        history.append(
            {"iteration": it + 1, "pairs": int(keep.sum()), "mean_distance_before": mean, "median_distance_before": median}
        )
        if abs(prev - mean) < 1e-7:
            break
        prev = mean
    final_dist, _ = nearest_neighbors(current, dst)
    return total_s, total_r, total_t, {
        "iterations_run": len(history),
        "history": history,
        "final_mean_nn": float(np.mean(final_dist)) if len(final_dist) else None,
        "final_median_nn": float(np.median(final_dist)) if len(final_dist) else None,
    }


def camera_centers_from_extrinsics(extrinsics: np.ndarray) -> np.ndarray:
    value = np.asarray(extrinsics, dtype=np.float64)
    if value.ndim == 4 and value.shape[0] == 1:
        value = value[0]
    return -np.einsum("...ji,...j->...i", value[..., :3, :3], value[..., :3, 3])


def camera_center_from_projection(matrix: np.ndarray) -> np.ndarray:
    _, _, vh = np.linalg.svd(np.asarray(matrix, dtype=np.float64).reshape(3, 4))
    center_h = vh[-1]
    return center_h[:3] / center_h[3]


def _parse_views(views: str | tuple[int, ...] | list[int]) -> list[int]:
    if isinstance(views, str):
        if "-" in views and "," not in views:
            lo, hi = (int(x) for x in views.split("-", 1))
            return list(range(lo, hi + 1))
        return [int(x) for x in views.replace(" ", "").split(",") if x]
    return [int(x) for x in views]


def estimate_dtu_camera_transform(
    forward_npz: str | Path,
    calib_dir: str | Path,
    output_json: str | Path,
    views: str | tuple[int, ...] | list[int] = "1-49",
    reverse_dtu_order: bool = False,
    no_scale: bool = False,
) -> dict:
    with np.load(forward_npz, allow_pickle=False) as data:
        if "extrinsics" not in data:
            raise KeyError(f"extrinsics not found in {forward_npz}; keys={sorted(data.files)}")
        pred_centers = camera_centers_from_extrinsics(data["extrinsics"])
    gt_centers = np.stack(
        [camera_center_from_projection(np.loadtxt(Path(calib_dir) / f"pos_{v:03d}.txt")) for v in _parse_views(views)]
    )
    if reverse_dtu_order:
        gt_centers = gt_centers[::-1]
    if len(pred_centers) != len(gt_centers):
        raise ValueError(f"prediction has {len(pred_centers)} centers but DTU views have {len(gt_centers)}")
    scale, rotation, translation = umeyama(pred_centers, gt_centers, with_scale=not no_scale)
    aligned = apply_similarity(pred_centers, scale, rotation, translation)
    residual = np.linalg.norm(aligned - gt_centers, axis=1)
    payload = {
        "source": "dtu_camera_center_umeyama_gt_assisted",
        "npz": str(forward_npz),
        "calib_dir": str(calib_dir),
        "views": _parse_views(views),
        "reverse_dtu_order": bool(reverse_dtu_order),
        "camera_center_residual_mm": {
            "min": float(np.min(residual)),
            "median": float(np.median(residual)),
            "mean": float(np.mean(residual)),
            "max": float(np.max(residual)),
        },
        "transform": {"scale": scale, "rotation": rotation.tolist(), "translation": translation.tolist()},
    }
    output = Path(output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def load_dtu_assets(obs_mask_path: str | Path, plane_path: str | Path | None = None) -> dict[str, Any]:
    obs_mask_file = loadmat(str(obs_mask_path))
    assets = {
        "obs_mask": np.asarray(obs_mask_file["ObsMask"]),
        "bb": np.asarray(obs_mask_file["BB"], dtype=np.float64),
        "res": float(np.asarray(obs_mask_file["Res"]).reshape(-1)[0]),
        "plane": None,
    }
    if plane_path is not None and Path(plane_path).is_file():
        assets["plane"] = np.asarray(loadmat(str(plane_path))["P"], dtype=np.float64).reshape(4)
    return assets


def dtu_eval_masks(points: np.ndarray, assets: dict[str, Any], patch_size: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    pts = finite_points(points)
    obs_mask, bb, res = assets["obs_mask"], assets["bb"], float(assets["res"])
    inbound = ((pts >= bb[:1] - patch_size) & (pts < bb[1:] + patch_size * 2)).all(axis=-1)
    data_in = pts[inbound]
    if len(data_in) == 0:
        return data_in, data_in[:0]
    data_grid = np.around((data_in - bb[:1]) / res).astype(np.int64)
    grid_inbound = ((data_grid >= 0) & (data_grid < np.asarray(obs_mask.shape))).all(axis=-1)
    data_grid_in = data_grid[grid_inbound]
    if len(data_grid_in) == 0:
        return data_in, data_in[:0]
    in_obs = obs_mask[data_grid_in[:, 0], data_grid_in[:, 1], data_grid_in[:, 2]].astype(bool)
    return data_in, data_in[grid_inbound][in_obs]


def dtu_accuracy_icp_refine(
    src: np.ndarray,
    stl: np.ndarray,
    assets: dict[str, Any],
    iterations: int = 30,
    trim_fraction: float = 0.9,
    max_correspondence: float | None = 20.0,
    with_scale: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, Any]]:
    current = finite_points(src)
    stl = finite_points(stl)
    total_s, total_r, total_t = 1.0, np.eye(3), np.zeros(3)
    history = []
    prev = np.inf
    for it in range(max(0, int(iterations))):
        _, data_in_obs = dtu_eval_masks(current, assets)
        if len(data_in_obs) < 3:
            history.append(
                {"iteration": it + 1, "pairs": 0, "data_in_obs_points": int(len(data_in_obs)), "stop_reason": "too_few_obsmask_points"}
            )
            break
        dist, idx = nearest_neighbors(data_in_obs, stl)
        keep = np.isfinite(dist)
        if max_correspondence is not None and max_correspondence > 0:
            keep &= dist <= max_correspondence
        if 0 < trim_fraction < 1 and np.any(keep):
            keep &= dist <= np.quantile(dist[keep], trim_fraction)
        if int(keep.sum()) < 3:
            history.append(
                {"iteration": it + 1, "pairs": int(keep.sum()), "data_in_obs_points": int(len(data_in_obs)), "stop_reason": "too_few_kept_pairs"}
            )
            break
        ds, dr, dt = umeyama(data_in_obs[keep], stl[idx[keep]], with_scale=with_scale)
        current = apply_similarity(current, ds, dr, dt)
        total_s, total_r, total_t = compose_similarity(ds, dr, dt, total_s, total_r, total_t)
        mean = float(dist[keep].mean())
        median = float(np.median(dist[keep]))
        history.append(
            {
                "iteration": it + 1,
                "pairs": int(keep.sum()),
                "data_in_obs_points": int(len(data_in_obs)),
                "mean_accuracy_before": mean,
                "median_accuracy_before": median,
            }
        )
        if abs(prev - mean) < 1e-7:
            break
        prev = mean
    _, final_obs = dtu_eval_masks(current, assets)
    final_dist = nearest_neighbors(final_obs, stl)[0] if len(final_obs) and len(stl) else np.asarray([], np.float64)
    return total_s, total_r, total_t, {
        "objective": "dtu_accuracy",
        "iterations_run": len([h for h in history if h.get("pairs", 0) >= 3]),
        "history": history,
        "final_data_in_obs_points": int(len(final_obs)),
        "final_mean_accuracy_nn": float(np.mean(final_dist)) if len(final_dist) else None,
        "final_median_accuracy_nn": float(np.median(final_dist)) if len(final_dist) else None,
    }


def read_similarity_json(path: str | Path) -> tuple[float, np.ndarray, np.ndarray]:
    payload = json.loads(Path(path).read_text())
    transform = payload.get("transform", payload)
    return (
        float(transform["scale"]),
        np.asarray(transform["rotation"], dtype=np.float64).reshape(3, 3),
        np.asarray(transform["translation"], dtype=np.float64).reshape(3),
    )


def align_dtu_scene(
    forward_npz: str | Path,
    gt_ply: str | Path,
    init_transform_json: str | Path,
    obs_mask_path: str | Path,
    plane_path: str | Path | None,
    output_transform_json: str | Path,
    voxel_size: float = 0.2,
    max_icp_points: int = 200000,
    iterations: int = 30,
    trim_fraction: float = 0.9,
    max_correspondence: float | None = 20.0,
    with_scale: bool = False,
) -> dict:
    with np.load(forward_npz, allow_pickle=False) as z:
        raw = np.asarray(z["world_points_from_depth"])[0].reshape(-1, 3)
    gt = read_points(gt_ply)
    coarse_s, coarse_r, coarse_t = read_similarity_json(init_transform_json)
    pred_coarse = apply_similarity(raw, coarse_s, coarse_r, coarse_t)
    work_pred = deterministic_sample(voxel_downsample(pred_coarse, voxel_size), max_icp_points)
    work_gt = deterministic_sample(voxel_downsample(gt, voxel_size), max_icp_points)
    assets = load_dtu_assets(obs_mask_path, plane_path)
    icp_s, icp_r, icp_t, icp_info = dtu_accuracy_icp_refine(
        work_pred,
        work_gt,
        assets,
        iterations=iterations,
        trim_fraction=trim_fraction,
        max_correspondence=max_correspondence,
        with_scale=with_scale,
    )
    total_s, total_r, total_t = compose_similarity(icp_s, icp_r, icp_t, coarse_s, coarse_r, coarse_t)
    payload = {
        "pred": str(forward_npz),
        "gt": str(gt_ply),
        "coarse": {
            "source": str(init_transform_json),
            "scale": coarse_s,
            "rotation": coarse_r.tolist(),
            "translation": coarse_t.tolist(),
        },
        "icp": {"scale": icp_s, "rotation": icp_r.tolist(), "translation": icp_t.tolist(), **icp_info},
        "transform": {"scale": total_s, "rotation": total_r.tolist(), "translation": total_t.tolist()},
        "notes": "Apply as aligned = scale * (points @ rotation.T) + translation.",
    }
    output = Path(output_transform_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def deterministic_mesh_reference(mesh_path: str | Path, count: int, seed: int) -> np.ndarray:
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty() or not mesh.has_triangles():
        raise ValueError(f"invalid GT triangle mesh: {mesh_path}")
    o3d.utility.random.seed(int(seed))
    cloud = mesh.sample_points_uniformly(number_of_points=int(count), use_triangle_normal=False)
    points = np.asarray(cloud.points, dtype=np.float64)
    if len(points) != count or not np.isfinite(points).all():
        raise RuntimeError(f"bad deterministic mesh sample: {points.shape}")
    return points


def align_mesh_scene(
    forward_npz: str | Path,
    manifest_path: str | Path,
    scene: str,
    gt_mesh_path: str | Path,
    output_transform_json: str | Path,
    root: str | Path,
    voxel_m: float,
    max_points: int = 200000,
    iterations: int = 30,
    trim_fraction: float = 0.9,
    max_correspondence_m: float = 0.05,
    gt_sample_count: int = 1000000,
) -> dict:
    rows = manifest_rows(manifest_path, scene, root)
    with np.load(forward_npz, allow_pickle=False) as z:
        dense = np.asarray(z["world_points_from_depth"])[0]
        raw = dense.reshape(-1, 3)
        pred_centers = camera_centers_from_extrinsics(z["extrinsics"])
    gt_centers = gt_camera_centers(rows)
    s0, r0, t0 = umeyama(pred_centers, gt_centers, with_scale=True)
    center_residual = np.linalg.norm(apply_similarity(pred_centers, s0, r0, t0) - gt_centers, axis=1)
    eval_mask = evaluation_depth_mask(rows, dense.shape[1], dense.shape[2]).reshape(-1)
    population = np.isfinite(raw).all(1) & (np.linalg.norm(raw, axis=1) > 1e-8) & eval_mask
    coarse = apply_similarity(raw[population], s0, r0, t0)
    gt = deterministic_mesh_reference(gt_mesh_path, gt_sample_count, 7202700 + sum(map(ord, scene)))
    work_pred = deterministic_sample(voxel_downsample(coarse, voxel_m), max_points)
    work_gt = deterministic_sample(voxel_downsample(gt, voxel_m), max_points)
    si, ri, ti, icp_info = icp_refine(
        work_pred,
        work_gt,
        iterations=iterations,
        trim_fraction=trim_fraction,
        max_correspondence=max_correspondence_m,
        with_scale=False,
    )
    total_s, total_r, total_t = compose_similarity(si, ri, ti, s0, r0, t0)
    payload = {
        "contract_version": "bgr_mesh_alignment_v1",
        "scene": scene,
        "source": "gt_camera_center_sim3_then_complete_cloud_accuracy_side_icp",
        "population_definition": "finite_nonzero_prediction_and_resized_gt_depth_valid_mask",
        "population_count": int(population.sum()),
        "gt_mesh": str(gt_mesh_path),
        "gt_reference_sample_count": int(gt_sample_count),
        "camera_center_sim3": {
            "scale": s0,
            "rotation": r0.tolist(),
            "translation": t0.tolist(),
            "residual_m": {
                "median": float(np.median(center_residual)),
                "mean": float(center_residual.mean()),
                "max": float(center_residual.max()),
            },
        },
        "icp": {
            "scale": si,
            "rotation": ri.tolist(),
            "translation": ti.tolist(),
            "voxel_m": voxel_m,
            "max_points": max_points,
            "iterations_requested": iterations,
            "trim_fraction": trim_fraction,
            "max_correspondence_m": max_correspondence_m,
            **icp_info,
        },
        "transform": {"scale": total_s, "rotation": total_r.tolist(), "translation": total_t.tolist()},
        "frozen_across_methods_and_retentions": True,
    }
    output = Path(output_transform_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload
