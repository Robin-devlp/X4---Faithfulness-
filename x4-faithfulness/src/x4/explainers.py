"""The two explanation methods of X4, each in two settings.

* Occlusion (Captum `Occlusion`): slide a grey patch over the image and record how much the pneumonia logit
  drops. Positive value = hiding this region lowers the pneumonia score = evidence FOR pneumonia.
  Model-agnostic, needs (H/stride)^2 forward passes.
* Integrated Gradients (Captum `IntegratedGradients`): fade the image in from a baseline (black, or a blurred
  copy of the image) and sum the gradients along the way. Completeness: the attributions add up to
  logit(x) - logit(baseline); the gap is the "convergence delta".

All functions take a model in eval mode and raw images x (B, 1, H, W) in [0, 1], and explain output 0
(the single pneumonia logit). They return attribution maps of the same shape as x.
"""

import math
import time

import torch
from captum.attr import IntegratedGradients, Occlusion
from torchvision.transforms.v2 import functional as TF

from x4.config import load_config

_CFG = load_config()["explain"]


def blur_baseline(x: torch.Tensor, sigma: float = _CFG["ig"]["blur_sigma"]) -> torch.Tensor:
    k = 2 * math.ceil(3 * sigma) + 1
    return TF.gaussian_blur(x, kernel_size=[k, k], sigma=[sigma, sigma])


def occlusion(model, x: torch.Tensor, patch: int, stride: int, fill: float = _CFG["occlusion"]["fill"]):
    return Occlusion(model).attribute(
        x, sliding_window_shapes=(1, patch, patch), strides=(1, stride, stride),
        baselines=fill, target=0, perturbations_per_eval=64,
    )


def integrated_gradients(model, x: torch.Tensor, baseline: str, n_steps: int = _CFG["ig"]["n_steps"],
                         internal_batch_size: int = _CFG["ig"]["internal_batch_size"]):
    """Returns (attributions, convergence_delta per image)."""
    if baseline == "black":
        b = torch.zeros_like(x)
    elif baseline == "blur":
        b = blur_baseline(x)
    else:
        raise ValueError(f"unknown baseline: {baseline}")
    return IntegratedGradients(model).attribute(
        x, baselines=b, target=0, n_steps=n_steps, internal_batch_size=internal_batch_size,
        return_convergence_delta=True,
    )


# The four explanation variants used throughout the project.
VARIANTS: dict[str, dict] = {
    **{k: {"method": "occlusion", **v} for k, v in _CFG["occlusion"]["variants"].items()},
    **{k: {"method": "ig", **v} for k, v in _CFG["ig"]["variants"].items()},
}


def explain(model, x: torch.Tensor, variant: str) -> dict:
    """Run one variant. Returns {"attr": (B,1,H,W) tensor, "seconds": float, "delta": tensor | None}."""
    spec = VARIANTS[variant]
    model.eval()
    t0 = time.perf_counter()
    if spec["method"] == "occlusion":
        attr, delta = occlusion(model, x, spec["patch"], spec["stride"]), None
    else:
        attr, delta = integrated_gradients(model, x, spec["baseline"])
    return {"attr": attr.detach(), "seconds": time.perf_counter() - t0, "delta": delta}
