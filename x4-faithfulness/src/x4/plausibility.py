"""Plausibility (does the map point at the lungs?) and map-to-map similarity (how stable is a heatmap?)."""

import numpy as np
from scipy.stats import spearmanr


def evidence(attr: np.ndarray, target: str) -> np.ndarray:
    """Attribution oriented towards the explained class (maps explain the pneumonia logit)."""
    return attr if target == "pneumonia" else -attr


def inside_share(ev: np.ndarray, mask: np.ndarray) -> float:
    """Share of the POSITIVE evidence mass that falls inside the mask. Chance level = mask area fraction."""
    pos = np.clip(ev.reshape(mask.shape), 0, None)
    total = pos.sum()
    return float(pos[mask].sum() / total) if total > 0 else float("nan")


def top_k_inside(ev: np.ndarray, mask: np.ndarray, k: float = 0.10) -> float:
    """Share of the top-k% evidence pixels that lie inside the mask."""
    e = ev.reshape(-1)
    n = max(1, round(k * e.size))
    top = np.argpartition(-e, n - 1)[:n]
    return float(mask.reshape(-1)[top].mean())


def top_k_set(ev: np.ndarray, k: float = 0.10) -> np.ndarray:
    e = ev.reshape(-1)
    n = max(1, round(k * e.size))
    out = np.zeros(e.size, dtype=bool)
    out[np.argpartition(-e, n - 1)[:n]] = True
    return out


def coarse(attr: np.ndarray, block: int = 8) -> np.ndarray:
    """Average-pool a (.., H, W) map into blocks, to compare pixel-level and patch-level maps fairly."""
    a = attr.reshape(attr.shape[-2], attr.shape[-1])
    h, w = a.shape
    return a.reshape(h // block, block, w // block, block).mean(axis=(1, 3))


def similarity(a: np.ndarray, b: np.ndarray, target: str, k: float = 0.10) -> dict:
    """Spearman rank correlation of the two maps, and IoU of their top-k% evidence pixels."""
    rho = spearmanr(a.reshape(-1), b.reshape(-1)).statistic
    ta, tb = top_k_set(evidence(a, target), k), top_k_set(evidence(b, target), k)
    iou = (ta & tb).sum() / (ta | tb).sum()
    return {"spearman": float(rho), "iou_top10": float(iou)}
