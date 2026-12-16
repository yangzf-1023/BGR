"""Frozen RGB-only forwards for the four models in the main table."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .datasets import list_images

CONTRACT_VERSION = "bgr_forward_v1"


def c2w_to_w2c(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    y = np.broadcast_to(np.eye(4, dtype=np.float32), x.shape).copy()
    rotation, translation = x[..., :3, :3], x[..., :3, 3]
    rotation_t = np.swapaxes(rotation, -1, -2)
    y[..., :3, :3] = rotation_t
    y[..., :3, 3] = -np.einsum("...ij,...j->...i", rotation_t, translation)
    return y[..., :3, :]


def _insert_repo(path: str | Path | None) -> None:
    if path is None:
        return
    repo = Path(path)
    if repo.is_dir() and str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    src = repo / "src"
    if src.is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))


def _torch_autocast(device: str):
    import torch

    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def _decode_omega_pose(predictions: dict, image_hw: tuple[int, int]):
    from vggt_omega.utils.pose_enc import encoding_to_camera

    return encoding_to_camera(predictions["pose_enc"], image_hw)


def _unproject_omega_depth(depth, extrinsics_w2c, intrinsics):
    import torch

    if depth.ndim == 4:
        depth = depth.unsqueeze(-1)
    if depth.ndim != 5 or depth.shape[-1] != 1:
        raise ValueError(f"depth must be [B,S,H,W,1] or [B,S,H,W], got {tuple(depth.shape)}")
    b, s, h, w, _ = depth.shape
    device, dtype = depth.device, depth.dtype
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    z = depth[..., 0]
    fx = intrinsics[..., 0, 0].to(device=device, dtype=dtype).view(b, s, 1, 1)
    fy = intrinsics[..., 1, 1].to(device=device, dtype=dtype).view(b, s, 1, 1)
    cx = intrinsics[..., 0, 2].to(device=device, dtype=dtype).view(b, s, 1, 1)
    cy = intrinsics[..., 1, 2].to(device=device, dtype=dtype).view(b, s, 1, 1)
    x = (xx.view(1, 1, h, w) - cx) / fx.clamp_min(1e-8) * z
    y = (yy.view(1, 1, h, w) - cy) / fy.clamp_min(1e-8) * z
    cam_points = torch.stack([x, y, z], dim=-1)
    rotation = extrinsics_w2c[..., :3, :3].to(device=device, dtype=dtype)
    translation = extrinsics_w2c[..., :3, 3].to(device=device, dtype=dtype)
    return torch.einsum("bsji,bshwj->bshwi", rotation, cam_points - translation[:, :, None, None, :])


def _omega_forward_with_tokens(model, images):
    import torch

    if len(images.shape) == 4:
        images = images.unsqueeze(0)
    device_type = "cuda" if images.device.type == "cuda" else "cpu"
    if device_type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype)
    else:
        autocast_ctx = torch.autocast(device_type="cpu", enabled=False)
    with autocast_ctx:
        aggregated_tokens_list, patch_token_start = model.aggregator(images)
    final_tokens = aggregated_tokens_list[-1]
    if final_tokens is None:
        raise ValueError("aggregator did not cache the final layer")
    predictions = {"camera_and_register_tokens": final_tokens[:, :, :patch_token_start].contiguous()}
    with torch.autocast(device_type=device_type, enabled=False):
        if model.camera_head is not None:
            predictions["pose_enc"] = model.camera_head(aggregated_tokens_list, patch_token_start=patch_token_start)
        if model.dense_head is not None:
            depth, depth_conf = model.dense_head(
                aggregated_tokens_list,
                images=images,
                patch_token_start=patch_token_start,
            )
            predictions["depth"] = depth
            predictions["depth_conf"] = depth_conf
        if model.text_alignment_head is not None:
            predictions.update(
                model.text_alignment_head(aggregated_tokens_list, patch_token_start=patch_token_start)
            )
    return predictions


def run_vggt(images: list[Path], checkpoint: str | Path, device: str, repo: str | Path | None = None, **_) -> dict:
    import torch
    from safetensors.torch import load_file

    _insert_repo(repo)
    from vggt.models.vggt import VGGT
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    imgs = load_and_preprocess_images([str(x) for x in images], mode="crop").to(device)
    model = VGGT()
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=False)
    model = model.eval().requires_grad_(False).to(device)
    with torch.inference_mode(), _torch_autocast(device):
        out = model(imgs)
    extrinsics, intrinsics = pose_encoding_to_extri_intri(out["pose_enc"], image_size_hw=imgs.shape[-2:])
    depth = out["depth"].float().cpu().numpy()
    en = extrinsics.float().cpu().numpy()
    kn = intrinsics.float().cpu().numpy()
    world = unproject_depth_map_to_point_map(depth[0], en[0], kn[0])[None]
    return {
        "world_points_from_depth": world,
        "depth": depth,
        "depth_conf": out["depth_conf"].float().cpu().numpy(),
        "extrinsics": en,
        "intrinsics": kn,
    }


def run_omega(images: list[Path], checkpoint: str | Path, device: str, repo: str | Path | None = None, **_) -> dict:
    import torch

    _insert_repo(repo)
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images

    imgs = load_and_preprocess_images(
        [str(x) for x in images], mode="balanced", image_resolution=512, patch_size=16
    ).to(device)
    model = VGGTOmega(patch_size=16)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    model = model.eval().requires_grad_(False).to(device)
    with torch.inference_mode(), _torch_autocast(device):
        pred = _omega_forward_with_tokens(model, imgs)
        extrinsics, intrinsics = _decode_omega_pose(pred, tuple(imgs.shape[-2:]))
        world = _unproject_omega_depth(pred["depth"], extrinsics, intrinsics)
    return {
        "world_points_from_depth": world.float().cpu().numpy(),
        "depth": pred["depth"].float().cpu().numpy(),
        "depth_conf": pred["depth_conf"].float().cpu().numpy(),
        "extrinsics": extrinsics.float().cpu().numpy(),
        "intrinsics": intrinsics.float().cpu().numpy(),
    }


def run_pi3x(
    images: list[Path],
    checkpoint: str | Path,
    device: str,
    repo: str | Path | None = None,
    pixel_limit: int = 255000,
    **_,
) -> dict:
    import torch

    _insert_repo(repo)
    from pi3.models.pi3x import Pi3X
    from pi3.utils.basic import load_images_as_tensor
    from pi3.utils.geometry import recover_intrinsic_from_rays_d

    imgs = load_images_as_tensor(str(images[0].parent), PIXEL_LIMIT=pixel_limit, verbose=True).to(device)
    model = Pi3X.from_pretrained(str(checkpoint), use_multimodal=False).eval()
    model.disable_multimodal()
    model.requires_grad_(False)
    model = model.to(device)
    with torch.inference_mode(), _torch_autocast(device):
        out = model(imgs=imgs[None])
    local_points = out["local_points"]
    intrinsics = recover_intrinsic_from_rays_d(
        torch.nn.functional.normalize(local_points, dim=-1),
        force_center_principal_point=True,
    )
    return {
        "world_points_from_depth": out["points"].float().cpu().numpy(),
        "depth": local_points[..., 2].float().cpu().numpy(),
        "depth_conf": torch.sigmoid(out["conf"]).float().cpu().numpy()[..., 0],
        "extrinsics": c2w_to_w2c(out["camera_poses"].float().cpu().numpy()),
        "intrinsics": intrinsics.float().cpu().numpy(),
    }


def run_da3(
    images: list[Path],
    checkpoint: str | Path,
    device: str,
    repo: str | Path | None = None,
    process_res: int = 504,
    **_,
) -> dict:
    import torch

    _insert_repo(repo)
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(str(checkpoint)).to(device)
    out = model.inference(
        [str(x) for x in images],
        extrinsics=None,
        intrinsics=None,
        align_to_input_ext_scale=False,
        infer_gs=False,
        use_ray_pose=False,
        process_res=process_res,
        export_dir=None,
    )
    depth = np.asarray(out.depth, np.float32)
    intr = np.asarray(out.intrinsics, np.float32)
    ext = np.asarray(out.extrinsics, np.float32)
    s, h, w = depth.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    pix = np.stack([xx, yy, np.ones_like(xx)], -1)
    cam = np.einsum("sij,hwj->shwi", np.linalg.inv(intr), pix) * depth[..., None]
    rotation, translation = ext[:, :3, :3], ext[:, :3, 3]
    world = np.einsum("sji,shwj->shwi", rotation, cam - translation[:, None, None, :])
    return {
        "world_points_from_depth": world[None],
        "depth": depth[None],
        "depth_conf": np.asarray(out.conf, np.float32)[None],
        "extrinsics": ext[None],
        "intrinsics": intr[None],
    }


MODEL_RUNNERS = {
    "omega": run_omega,
    "da3": run_da3,
    "pi3x": run_pi3x,
    "vggt_d": run_vggt,
}


def run_forward(
    model: str,
    image_dir: str | Path,
    checkpoint: str | Path,
    output_npz: str | Path,
    device: str = "auto",
    repo: str | Path | None = None,
    **kwargs,
) -> dict:
    import torch

    if model not in MODEL_RUNNERS:
        raise ValueError(f"unsupported model {model!r}; expected one of {sorted(MODEL_RUNNERS)}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    images = list_images(image_dir)
    t0 = time.time()
    arrays = MODEL_RUNNERS[model](images, checkpoint, device, repo=repo, **kwargs)
    for key, value in arrays.items():
        value = np.asarray(value)
        if not np.isfinite(value).all():
            raise ValueError(f"{key} contains non-finite values")
        arrays[key] = value
    output = Path(output_npz)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        **arrays,
        contract_version=np.asarray(CONTRACT_VERSION),
        model_name=np.asarray(model),
        image_names=np.asarray([p.name for p in images]),
    )
    meta = {
        "contract_version": CONTRACT_VERSION,
        "model": model,
        "rgb_only": True,
        "image_count": len(images),
        "checkpoint": str(checkpoint),
        "device": device,
        "elapsed_seconds": time.time() - t0,
        "shapes": {key: list(value.shape) for key, value in arrays.items()},
    }
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta
