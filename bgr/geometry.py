"""Dense cross-view depth residual, dispersion, and support."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

CONTRACT_VERSION = "bgr_dense_geometry_v1"


def compute_dense_geometry_arrays(
    depth: np.ndarray,
    world_points: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    device: str = "auto",
    chunk_size: int = 32768,
) -> dict[str, np.ndarray]:
    import torch
    import torch.nn.functional as F

    depth_np = np.asarray(depth, np.float32)
    if depth_np.shape[-1:] == (1,):
        depth_np = depth_np[..., 0]
    world_np = np.asarray(world_points, np.float32)
    ext_np = np.asarray(extrinsics, np.float32)
    intr_np = np.asarray(intrinsics, np.float32)
    if depth_np.ndim != 4 or world_np.ndim != 5:
        raise ValueError((depth_np.shape, world_np.shape))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    depth_t = torch.from_numpy(depth_np).to(device)
    world_t = torch.from_numpy(world_np).to(device)
    ext_t = torch.from_numpy(ext_np).to(device)
    intr_t = torch.from_numpy(intr_np).to(device)
    b, s, h, w = depth_t.shape
    if b != 1:
        raise ValueError("batch size must be one")
    depth_img = depth_t[0, :, None]
    world_img = world_t[0].permute(0, 3, 1, 2)
    out_median = np.empty((s, h, w), np.float32)
    out_mad = np.empty((s, h, w), np.float32)
    out_count = np.empty((s, h, w), np.uint8)
    out_valid = np.empty((s, h, w), bool)
    with torch.inference_mode():
        for qi in range(s):
            query = world_t[0, qi].reshape(-1, 3)
            meds, mads, counts, valids = [], [], [], []
            for start in range(0, len(query), chunk_size):
                q = query[start : start + chunk_size]
                n = len(q)
                ones = torch.ones(n, 1, device=q.device, dtype=q.dtype)
                cam = torch.einsum("sij,qj->sqi", ext_t[0], torch.cat([q, ones], dim=-1))
                zproj = cam[..., 2]
                zs = zproj.clamp_min(1e-8)
                u = intr_t[0, :, 0, 0, None] * (cam[..., 0] / zs) + intr_t[0, :, 0, 2, None]
                v = intr_t[0, :, 1, 1, None] * (cam[..., 1] / zs) + intr_t[0, :, 1, 2, None]
                grid = torch.stack([2 * u / max(w - 1, 1) - 1, 2 * v / max(h - 1, 1) - 1], dim=-1).reshape(s, n, 1, 2)
                sd = F.grid_sample(depth_img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0, :, 0]
                sw = F.grid_sample(world_img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, :, :, 0].permute(0, 2, 1)
                valid = (
                    (zproj > 1e-8)
                    & (u >= 0)
                    & (u <= w - 1)
                    & (v >= 0)
                    & (v <= h - 1)
                    & torch.isfinite(sd)
                    & torch.isfinite(sw).all(-1)
                )
                valid[qi] = False
                residual = (zproj - sd).abs() / (zproj.abs() + sd.abs() + 1e-6)
                residual = torch.where(valid, residual, torch.full_like(residual, float("nan")))
                med = torch.nanmedian(residual, dim=0).values
                mad = torch.nanmedian((residual - med[None]).abs(), dim=0).values
                meds.append(torch.nan_to_num(med, nan=float("inf"), posinf=float("inf"), neginf=float("inf")).cpu().numpy())
                mads.append(torch.nan_to_num(mad, nan=0.0, posinf=0.0, neginf=0.0).cpu().numpy())
                counts.append(valid.sum(0).to(torch.uint8).cpu().numpy())
                valids.append(valid.any(0).cpu().numpy())
            out_median[qi] = np.concatenate(meds).reshape(h, w)
            out_mad[qi] = np.concatenate(mads).reshape(h, w)
            out_count[qi] = np.concatenate(counts).reshape(h, w)
            out_valid[qi] = np.concatenate(valids).reshape(h, w)
    return {
        "dense_depth_residual": out_median,
        "dense_depth_residual_mad": out_mad,
        "dense_support_count": out_count,
        "dense_geometry_valid": out_valid,
    }


def compute_dense_geometry(
    forward_npz: str | Path,
    output_npz: str | Path,
    device: str = "auto",
    chunk_size: int = 32768,
) -> dict:
    t0 = time.time()
    with np.load(forward_npz, allow_pickle=False) as z:
        arrays = compute_dense_geometry_arrays(
            z["depth"],
            z["world_points_from_depth"],
            z["extrinsics"],
            z["intrinsics"],
            device=device,
            chunk_size=chunk_size,
        )
    output = Path(output_npz)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **arrays,
        contract_version=np.asarray(CONTRACT_VERSION),
    )
    meta = {
        "contract_version": CONTRACT_VERSION,
        "input": str(forward_npz),
        "output": str(output),
        "shape": list(arrays["dense_depth_residual"].shape),
        "chunk_size": chunk_size,
        "device": device,
        "valid_fraction": float(arrays["dense_geometry_valid"].mean()),
        "support_count_mean": float(arrays["dense_support_count"].mean()),
        "mad_mean": float(arrays["dense_depth_residual_mad"].mean()),
        "elapsed_seconds": time.time() - t0,
    }
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta
