"""Per-scene point reliability evaluation for the BGR main table."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

from .align import apply_similarity, read_points, read_similarity_json
from .datasets import evaluation_depth_mask, manifest_rows
from .metrics import reliability_metrics
from .score import bgr_score

CONTRACT_VERSION = "bgr_main_scene_v1"


def _make_crc_table() -> list[int]:
    table = []
    for index in range(256):
        crc = index << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else (crc << 1) & 0xFFFFFFFF
        table.append(crc)
    return table


_CRC_TABLE = _make_crc_table()


def posix_cksum(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _CRC_TABLE[((crc >> 24) ^ byte) & 0xFF]
    length = len(data)
    while length:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _CRC_TABLE[((crc >> 24) ^ (length & 0xFF)) & 0xFF]
        length >>= 8
    return (~crc) & 0xFFFFFFFF


def mesh_scene_seed(scene: str) -> int:
    return 7202700 + posix_cksum(scene.encode()) % 100000 + 1


def evaluation_mask_dtu(points: np.ndarray, obs_mask_path: str | Path) -> np.ndarray:
    data = loadmat(str(obs_mask_path))
    obs, bb = np.asarray(data["ObsMask"]), np.asarray(data["BB"])
    resolution = float(np.asarray(data["Res"]).ravel()[0])
    inside = ((points >= bb[:1] - 60) & (points < bb[1:] + 120)).all(1)
    out = np.zeros(len(points), bool)
    ids = np.flatnonzero(inside)
    grid = np.rint((points[ids] - bb[:1]) / resolution).astype(int)
    legal = ((grid >= 0) & (grid < np.asarray(obs.shape))).all(1)
    ids, grid = ids[legal], grid[legal]
    out[ids] = obs[grid[:, 0], grid[:, 1], grid[:, 2]].astype(bool)
    return out


def point_to_mesh_distance(points: np.ndarray, mesh_path: str | Path, chunk_size: int = 1_000_000) -> np.ndarray:
    import open3d as o3d

    legacy = o3d.io.read_triangle_mesh(str(mesh_path))
    mesh = o3d.t.geometry.TriangleMesh.from_legacy(legacy)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    value = np.asarray(points, dtype=np.float32)
    output = np.empty(len(value), dtype=np.float32)
    for start in range(0, len(value), chunk_size):
        query = o3d.core.Tensor(value[start : start + chunk_size], dtype=o3d.core.Dtype.Float32)
        output[start : start + chunk_size] = scene.compute_distance(query).numpy()
    return output


def _load_geometry(geometry_npz: str | Path, uncertainty_npz: str | Path | None = None):
    with np.load(geometry_npz, allow_pickle=False) as z:
        median = np.asarray(z["dense_depth_residual"]).reshape(-1)
        valid = np.asarray(z["dense_geometry_valid"], bool).reshape(-1)
        has_uncertainty = "dense_depth_residual_mad" in z and "dense_support_count" in z
        if has_uncertainty:
            mad = np.asarray(z["dense_depth_residual_mad"]).reshape(-1)
            count = np.asarray(z["dense_support_count"]).reshape(-1)
    if not has_uncertainty:
        if uncertainty_npz is None:
            raise ValueError("geometry file lacks MAD/support arrays; pass uncertainty_npz")
        with np.load(uncertainty_npz, allow_pickle=False) as z:
            mad = np.asarray(z["dense_depth_residual_mad"]).reshape(-1)
            count = np.asarray(z["dense_support_count"]).reshape(-1)
    return median, mad, count, valid


def _score_and_measure(error: np.ndarray, native: np.ndarray, median: np.ndarray, mad: np.ndarray, count: np.ndarray, valid: np.ndarray):
    result = bgr_score(native, median, mad, count, valid)
    metrics = {
        "native": reliability_metrics(error, result["native_rank"]),
        "bgr": reliability_metrics(error, result["score"]),
    }
    diagnostics = {
        "fallback_fraction": float(np.mean(result["quality"] == 0)),
        "innovation_scale": float(result["residualization"]["scale"]),
        "scene_scale": float(result["scene_scale"]),
    }
    return metrics, diagnostics


def evaluate_dtu_scene(
    forward_npz: str | Path,
    geometry_npz: str | Path,
    transform_json: str | Path,
    obs_mask_path: str | Path,
    gt_points_path: str | Path,
    scene: int | str,
    model: str,
    output_json: str | Path,
    sample_max: int = 200000,
    uncertainty_npz: str | Path | None = None,
) -> dict:
    scene_id = int(scene)
    with np.load(forward_npz, allow_pickle=False) as z:
        raw = np.asarray(z["world_points_from_depth"])[0].reshape(-1, 3)
        native_all = np.asarray(z["depth_conf"]).reshape(-1).astype(np.float64)
    scale, rotation, translation = read_similarity_json(transform_json)
    points = float(scale) * (raw @ rotation.T) + translation
    population = np.isfinite(points).all(1) & evaluation_mask_dtu(points, obs_mask_path)
    ids = np.flatnonzero(population)
    if len(ids) == 0:
        raise ValueError(f"no valid points for DTU scan{scene_id}")
    index = np.sort(np.random.default_rng(730000 + scene_id).choice(ids, min(sample_max, len(ids)), replace=False))
    gt = read_points(gt_points_path)
    _, unique = np.unique(np.floor(gt).astype(np.int64), axis=0, return_index=True)
    tree = cKDTree(gt[np.sort(unique)])
    error = tree.query(points[index], workers=1)[0]
    median, mad, count, valid = _load_geometry(geometry_npz, uncertainty_npz)
    if not (len(raw) == len(native_all) == len(median) == len(mad) == len(count) == len(valid)):
        raise ValueError("dense input arrays have different lengths")
    metrics, diagnostics = _score_and_measure(
        error,
        native_all[index],
        median[index],
        mad[index],
        count[index],
        valid[index],
    )
    payload = {
        "contract_version": CONTRACT_VERSION,
        "dataset": "DTU-15",
        "model": model,
        "scene": f"scan{scene_id}",
        "sample_count": int(len(error)),
        "population_count": int(population.sum()),
        "metrics": metrics,
        "diagnostics": diagnostics,
        "inputs": {
            "forward": str(forward_npz),
            "geometry": str(geometry_npz),
            "transform": str(transform_json),
            "obs_mask": str(obs_mask_path),
            "gt_points": str(gt_points_path),
        },
    }
    output = Path(output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def evaluate_mesh_scene(
    dataset: str,
    forward_npz: str | Path,
    geometry_npz: str | Path,
    transform_json: str | Path,
    manifest_path: str | Path,
    scene: str,
    model: str,
    output_json: str | Path,
    root: str | Path,
    gt_mesh_path: str | Path | None = None,
    sample_max: int = 200000,
    uncertainty_npz: str | Path | None = None,
) -> dict:
    with np.load(forward_npz, allow_pickle=False) as z:
        dense = np.asarray(z["world_points_from_depth"])[0]
        raw = dense.reshape(-1, 3)
        native_all = np.asarray(z["depth_conf"]).reshape(-1).astype(np.float64)
    rows = manifest_rows(manifest_path, scene, root)
    if gt_mesh_path is None:
        if rows[0].get("gt_mesh_path"):
            gt_mesh_path = rows[0]["gt_mesh_path"]
        else:
            gt_mesh_path = Path(root) / f"data/raw/external_generalization/7scenes/7Scenes/meshes/{scene}.ply"
    scale, rotation, translation = read_similarity_json(transform_json)
    points = apply_similarity(raw, scale, rotation, translation)
    mask = evaluation_depth_mask(rows, dense.shape[1], dense.shape[2]).reshape(-1)
    population = np.isfinite(points).all(1) & (np.linalg.norm(points, axis=1) > 1e-8) & mask
    ids = np.flatnonzero(population)
    if len(ids) == 0:
        raise ValueError(f"no valid points for {dataset}/{scene}")
    seed = mesh_scene_seed(scene)
    index = np.sort(np.random.default_rng(seed).choice(ids, min(sample_max, len(ids)), replace=False))
    error = 1000.0 * point_to_mesh_distance(points[index], gt_mesh_path)
    median, mad, count, valid = _load_geometry(geometry_npz, uncertainty_npz)
    if not (len(raw) == len(native_all) == len(median) == len(mad) == len(count) == len(valid)):
        raise ValueError("dense input arrays have different lengths")
    metrics, diagnostics = _score_and_measure(
        error,
        native_all[index],
        median[index],
        mad[index],
        count[index],
        valid[index],
    )
    payload = {
        "contract_version": CONTRACT_VERSION,
        "dataset": dataset,
        "model": model,
        "scene": scene,
        "sample_count": int(len(error)),
        "sample_seed": int(seed),
        "population_count": int(population.sum()),
        "metrics": metrics,
        "diagnostics": diagnostics,
        "inputs": {
            "forward": str(forward_npz),
            "geometry": str(geometry_npz),
            "transform": str(transform_json),
            "manifest": str(manifest_path),
            "gt_mesh": str(gt_mesh_path),
        },
    }
    output = Path(output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload
