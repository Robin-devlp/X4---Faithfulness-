"""Compute the four attribution maps once for a fixed set of test images, and cache them on disk.

Steps 4-6 (faithfulness, plausibility, sensitivity, outside-the-lungs) all reuse the same maps.
"""

import json
from pathlib import Path

import numpy as np
import torch

from x4.config import ROOT
from x4.explainers import VARIANTS, explain

CACHE_DIR = ROOT / "data" / "cache"


def select_images(y: torch.Tensor, p: torch.Tensor, n_per_class: int, seed: int) -> dict[str, list[int]]:
    """n correctly-predicted test images per class, drawn at random with a fixed seed."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, cls in (("pneumonia", 1), ("normal", 0)):
        ok = ((y == cls) & ((p > 0.5) == bool(cls))).nonzero().squeeze(1).numpy()
        out[name] = sorted(rng.choice(ok, size=min(n_per_class, len(ok)), replace=False).tolist())
    return out


def get_attributions(model, x: torch.Tensor, idx: list[int], version: str, batch: int = 10) -> dict:
    """{"attr": {variant: (N,1,H,W) float32 array}, "seconds_per_image": {variant: float}, "delta": {...}}."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"attributions_v{version}.npz"
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["idx"] == idx:
            arrays = np.load(path)
            print(f"loaded cached attributions {path.name}", flush=True)
            return {"attr": {v: arrays[v] for v in VARIANTS}, "seconds_per_image": meta["seconds_per_image"],
                    "delta": {v: arrays[f"delta_{v}"] for v in VARIANTS if f"delta_{v}" in arrays}}

    attr, seconds, delta = {}, {}, {}
    xs = x[idx]
    for v in VARIANTS:
        parts, dparts, total = [], [], 0.0
        for i in range(0, len(idx), batch):
            out = explain(model, xs[i : i + batch], v)
            parts.append(out["attr"].numpy().astype(np.float32))
            total += out["seconds"]
            if out["delta"] is not None:
                dparts.append(out["delta"].detach().numpy())
            print(f"  attributions {v}: {min(i + batch, len(idx))}/{len(idx)}", flush=True)
        attr[v] = np.concatenate(parts)
        seconds[v] = total / len(idx)
        if dparts:
            delta[v] = np.concatenate(dparts)

    np.savez_compressed(path, **attr, **{f"delta_{k}": d for k, d in delta.items()})
    meta_path.write_text(json.dumps({"idx": idx, "version": version, "seconds_per_image": seconds}))
    return {"attr": attr, "seconds_per_image": seconds, "delta": delta}


def cache_path(version: str) -> Path:
    return CACHE_DIR / f"attributions_v{version}.npz"
