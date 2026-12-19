"""Quality gate (course 7): the checks a candidate must pass before it receives an alias.

1. test AUC >= an absolute floor
2. if the alias already points to a model: beat it by more than `se_margin` standard errors of AUC
3. behavioural invariance: small brightness / rotation changes must not change the answer
"""

import json
import math

import torch
from torchvision.transforms.v2 import functional as TF

from x4.model import predict_proba


def auc_standard_error(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982) standard error of an AUC."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return math.sqrt(max(var, 0.0))


def invariance_check(model, x: torch.Tensor, cfg_inv: dict) -> dict:
    """Mean |delta p| and flip rate of the prediction under small, label-preserving perturbations."""
    p0 = predict_proba(model, x)
    b, r = cfg_inv["brightness"], cfg_inv["rotation_deg"]
    perturbations = {
        f"brightness_+{b:.0%}": (x * (1 + b)).clamp(0, 1),
        f"brightness_-{b:.0%}": (x * (1 - b)).clamp(0, 1),
        f"rotate_+{r:g}deg": TF.rotate(x, r),
        f"rotate_-{r:g}deg": TF.rotate(x, -r),
    }
    out = {}
    for name, xp in perturbations.items():
        p = predict_proba(model, xp)
        out[name] = {
            "mean_abs_dprob": float((p - p0).abs().mean()),
            "flip_rate": float(((p > 0.5) != (p0 > 0.5)).float().mean()),
        }
    return out


def region_check(model, x: torch.Tensor, regions: list[str]) -> dict:
    """Behavioural test derived from the explanations (report Q3): blurring regions OUTSIDE the anatomy of
    interest (image border, corners with L/R markers) must not change the answer."""
    from x4.regions import blur_region, region_masks

    masks = region_masks(x.shape[-1])
    p0 = predict_proba(model, x)
    out = {}
    for name in regions:
        p = predict_proba(model, blur_region(x, masks[name]))
        out[f"blur_{name}"] = {
            "mean_abs_dprob": float((p - p0).abs().mean()),
            "flip_rate": float(((p > 0.5) != (p0 > 0.5)).float().mean()),
        }
    return out


def run_gate(model, x_test, y_test, test_auc: float, champion_auc: float | None, cfg_gate: dict) -> dict:
    n_pos = int(y_test.sum())
    n_neg = len(y_test) - n_pos
    se = auc_standard_error(test_auc, n_pos, n_neg)
    inv = invariance_check(model, x_test, cfg_gate["invariance"])
    if "regions" in cfg_gate:
        inv.update(region_check(model, x_test, cfg_gate["regions"]))
    checks = {
        "auc_floor": test_auc >= cfg_gate["min_test_auc"],
        "beats_current": True if champion_auc is None else test_auc > champion_auc + cfg_gate["se_margin"] * se,
        "invariance": all(
            v["mean_abs_dprob"] <= cfg_gate["invariance"]["max_mean_abs_dprob"]
            and v["flip_rate"] <= cfg_gate["invariance"]["max_flip_rate"]
            for v in inv.values()
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "test_auc": test_auc,
        "auc_se": se,
        "current_alias_auc": champion_auc,
        "invariance": inv,
    }


def report_json(report: dict) -> str:
    return json.dumps(report, indent=2)
