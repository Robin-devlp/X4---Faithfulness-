"""Deletion curves: a faithfulness test for attribution maps.

Rank the pixels by how much the explanation says they support the explained class, replace the top
0 %, 5 %, ..., 100 % of them with a "removed" value, and record the model's probability for that class.
A faithful explanation ranks the truly important pixels first, so the probability falls quickly:
a lower area under the deletion curve (AUDC) means a more faithful explanation. A random ranking is the
reference every method must beat.
"""

import numpy as np
import torch

from x4.explainers import blur_baseline

FRACTIONS = np.round(np.arange(0, 1.0001, 0.05), 2)  # 0 %, 5 %, ..., 100 %  (21 points)
FILL_GREY = 0.572


def removal_image(x: torch.Tensor, how: str) -> torch.Tensor:
    """What a 'removed' pixel becomes. Every choice is itself an input the model reacts to."""
    if how == "blur":
        return blur_baseline(x)
    if how == "black":
        return torch.zeros_like(x)
    if how == "grey":
        return torch.full_like(x, FILL_GREY)
    raise ValueError(f"unknown removal: {how}")


def ranking_scores(attr: torch.Tensor, target: str, generator: torch.Generator | None = None) -> torch.Tensor:
    """Per-pixel importance for the target class, ties broken by tiny random noise (occlusion maps are blocky).

    The attributions explain the pneumonia logit, so evidence for 'normal' is the negative attribution.
    """
    s = attr if target == "pneumonia" else -attr
    noise = torch.randn(s.shape, generator=generator) * (s.abs().max() * 1e-6 + 1e-12)
    return s + noise


def random_scores(shape, generator: torch.Generator) -> torch.Tensor:
    return torch.rand(shape, generator=generator)


@torch.no_grad()
def deletion_curve(model, x1: torch.Tensor, scores: torch.Tensor, removal: str, target: str,
                   fractions: np.ndarray = FRACTIONS, return_logits: bool = False) -> np.ndarray:
    """Probability of `target` after deleting the top-k% pixels of `scores`. x1: (1, 1, H, W).

    With return_logits=True, returns the target-class logit instead (no saturation near p = 1).
    """
    _, _, h, w = x1.shape
    n = h * w
    order = torch.argsort(scores.reshape(-1), descending=True)
    repl = removal_image(x1, removal).reshape(-1)
    batch = x1.reshape(1, -1).repeat(len(fractions), 1)
    for i, f in enumerate(fractions):
        k = int(np.rint(f * n))
        if k:
            batch[i, order[:k]] = repl[order[:k]]
    logits = model(batch.reshape(len(fractions), 1, h, w)).squeeze(1)
    target_logits = logits if target == "pneumonia" else -logits
    return (target_logits if return_logits else torch.sigmoid(target_logits)).numpy()


def audc(curve: np.ndarray, fractions: np.ndarray = FRACTIONS) -> float:
    """Area under the deletion curve, in [0, 1]. Lower = the probability falls faster = more faithful."""
    return float(np.trapezoid(curve, fractions))
