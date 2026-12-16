"""Point reliability metrics (lower error and lower metric are better)."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr

_trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def risk_coverage_curve(error: np.ndarray, score: np.ndarray, points: int = 101):
    e = np.asarray(error, np.float64).reshape(-1)
    s = np.asarray(score, np.float64).reshape(-1)
    valid = np.isfinite(e) & np.isfinite(s)
    e, s = e[valid], s[valid]
    if len(e) == 0:
        raise ValueError("no finite error/score pairs")
    order = np.lexsort((np.arange(len(s)), -s))
    e = e[order]
    coverage = np.linspace(1.0 / points, 1.0, points)
    cumulative = np.cumsum(e)
    k = np.maximum(1, np.floor(coverage * len(e)).astype(np.int64))
    return coverage, cumulative[k - 1] / k


def ause(error: np.ndarray, score: np.ndarray, points: int = 101) -> float:
    e = np.asarray(error, np.float64).reshape(-1)
    s = np.asarray(score, np.float64).reshape(-1)
    valid = np.isfinite(e) & np.isfinite(s)
    e, s = e[valid], s[valid]
    if len(e) == 0:
        raise ValueError("no finite error/score pairs")
    coverage, risk = risk_coverage_curve(e, s, points)
    _, oracle = risk_coverage_curve(e, -e, points)
    return float(_trapezoid((risk - oracle) / max(float(np.mean(e)), 1e-12), coverage))


def aurc(error: np.ndarray, score: np.ndarray, points: int = 101) -> float:
    coverage, risk = risk_coverage_curve(error, score, points)
    return float(_trapezoid(risk, coverage))


def reliability_metrics(error: np.ndarray, score: np.ndarray) -> dict[str, float]:
    e = np.asarray(error, np.float64).reshape(-1)
    s = np.asarray(score, np.float64).reshape(-1)
    valid = np.isfinite(e) & np.isfinite(s)
    e, s = e[valid], s[valid]
    if len(e) == 0:
        raise ValueError("no finite error/score pairs")
    return {
        "spearman": float(spearmanr(e, s).statistic),
        "kendall": float(kendalltau(e, s).statistic),
        "ause": ause(e, s),
        "aurc_mm": aurc(e, s),
    }
