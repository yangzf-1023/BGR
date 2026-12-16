"""Native-anchored bounded geometry refinement (linear + clip)."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

MAD_TO_SIGMA = 1.4826
MEDIAN_SE_FACTOR = 1.2533141373155001
EPS = 1e-12


def rank01(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    x = np.asarray(values, np.float64).reshape(-1)
    mask = np.isfinite(x) if valid is None else (np.asarray(valid, bool).reshape(-1) & np.isfinite(x))
    out = np.zeros(len(x), np.float64)
    if not np.any(mask):
        return out
    ranks = rankdata(x[mask], method="average")
    out[mask] = (ranks - 1.0) / max(len(ranks) - 1, 1)
    return out


def _residualize(geometry_rank: np.ndarray, native_rank: np.ndarray, mask: np.ndarray):
    g = np.asarray(geometry_rank, np.float64).reshape(-1)
    n = np.asarray(native_rank, np.float64).reshape(-1)
    mask = np.asarray(mask, bool).reshape(-1) & np.isfinite(g) & np.isfinite(n)
    z = np.zeros_like(n)
    info = {"intercept": 0.0, "slope": 0.0, "median": 0.0, "scale": 0.0}
    if not np.any(mask):
        return z, info
    gv, nv = g[mask], n[mask]
    n_mean, g_mean = float(np.mean(nv)), float(np.mean(gv))
    n_delta = nv - n_mean
    denom = float(np.dot(n_delta, n_delta))
    slope = float(np.dot(n_delta, gv - g_mean) / denom) if denom > EPS else 0.0
    intercept = g_mean - slope * n_mean
    raw = gv - (intercept + slope * nv)
    median = float(np.median(raw))
    scale = float(MAD_TO_SIGMA * np.median(np.abs(raw - median)))
    if not np.isfinite(scale) or scale < EPS:
        scale = 0.0
    if scale > 0:
        z[mask] = (raw - median) / scale
    info.update(intercept=intercept, slope=slope, median=median, scale=scale)
    return z, info


def _quality(residual_median: np.ndarray, residual_mad: np.ndarray, support_count: np.ndarray, geometry_valid: np.ndarray):
    median = np.asarray(residual_median, np.float64).reshape(-1)
    mad = np.asarray(residual_mad, np.float64).reshape(-1)
    count = np.asarray(support_count, np.float64).reshape(-1)
    valid = np.asarray(geometry_valid, bool).reshape(-1)
    admitted = valid & np.isfinite(median) & np.isfinite(mad) & (mad >= 0) & (count >= 2)
    quality = np.zeros_like(median)
    se = np.zeros_like(median)
    if not np.any(admitted):
        return quality, se, 0.0
    center = float(np.median(median[admitted]))
    tau = float(MAD_TO_SIGMA * np.median(np.abs(median[admitted] - center)))
    if not np.isfinite(tau) or tau < EPS:
        return quality, se, 0.0
    se[admitted] = MEDIAN_SE_FACTOR * MAD_TO_SIGMA * mad[admitted] / np.sqrt(count[admitted])
    quality[admitted] = tau * tau / (tau * tau + se[admitted] * se[admitted])
    return np.clip(quality, 0.0, 1.0), se, tau


def bgr_score(
    native_confidence: np.ndarray,
    residual_median: np.ndarray,
    residual_mad: np.ndarray,
    support_count: np.ndarray,
    geometry_valid: np.ndarray,
) -> dict[str, np.ndarray | dict[str, float] | float]:
    native = np.asarray(native_confidence, np.float64).reshape(-1)
    median = np.asarray(residual_median, np.float64).reshape(-1)
    mad = np.asarray(residual_mad, np.float64).reshape(-1)
    count = np.asarray(support_count, np.float64).reshape(-1)
    valid = np.asarray(geometry_valid, bool).reshape(-1)
    if not (len(native) == len(median) == len(mad) == len(count) == len(valid)):
        raise ValueError("native, geometry, uncertainty, count, and valid arrays must have equal length")

    native_rank = rank01(native)
    rank_admitted = valid & np.isfinite(median) & (count >= 2)
    geometry_rank = rank01(-median, rank_admitted)
    innovation_z, fit = _residualize(geometry_rank, native_rank, rank_admitted)
    quality, se, tau = _quality(median, mad, count, valid)
    scale = float(fit["scale"])
    update = native_rank * (1.0 - native_rank) * quality * scale * innovation_z
    score = np.clip(native_rank + update, 0.0, 1.0)
    score[quality == 0] = native_rank[quality == 0]
    bad = ~np.isfinite(score)
    score[bad] = native_rank[bad]
    return {
        "native_rank": native_rank,
        "geometry_rank": geometry_rank,
        "innovation_z": innovation_z,
        "quality": quality,
        "residual_se": se,
        "scene_scale": tau,
        "residualization": fit,
        "update": update,
        "score": score,
    }
