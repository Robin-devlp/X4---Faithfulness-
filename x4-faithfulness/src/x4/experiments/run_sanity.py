"""Step 6b: model-randomisation sanity check (Adebayo et al. 2018, course 9 slide 20).

    uv run python -m x4.experiments.run_sanity --alias champion

Re-initialise the ResNet18 from the top down (fc, then layer4, layer3, ... cascading) and recompute the four
explanation maps. A map that explains the MODEL must change when the model is destroyed; a map that stays
similar is showing the IMAGE (e.g. its edges), not the model's reasoning.
Also compares each map with a plain edge detector (Sobel) applied to the image.
"""

import argparse
import copy
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from mlflow import MlflowClient
from scipy.stats import spearmanr
from skimage.filters import sobel

from x4 import mlflow_utils
from x4.attr_cache import get_attributions, select_images
from x4.config import ROOT, load_config
from x4.data import load_split
from x4.explainers import VARIANTS, explain
from x4.model import predict_proba
from x4.viz import VARIANT_LABELS, overlay

# cascading randomisation, top (output) first
LEVELS = [("fc", ["fc"]), ("layer4", ["layer4"]), ("layer3", ["layer3"]), ("layer2", ["layer2"]),
          ("layer1+conv1", ["layer1", "conv1", "bn1"])]


def reinit(module: torch.nn.Module) -> None:
    for m in module.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()


def rho(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(a.reshape(-1), b.reshape(-1)).statistic)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--n_per_class", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config()
    model, mv = mlflow_utils.load_by_alias(cfg, args.alias)
    if not hasattr(model, "backbone"):
        raise SystemExit("the cascading randomisation is written for the ResNet18 model")
    x, y = load_split("test", cfg["data_dir"], cfg["img_size"])
    p = predict_proba(model, x)
    sel = select_images(y, p, cfg["faithfulness"]["n_per_class"], cfg["seed"])
    idx_all = sel["pneumonia"] + sel["normal"]
    cached = get_attributions(model, x, idx_all, mv.version)["attr"]
    pick = list(range(args.n_per_class)) + list(range(len(sel["pneumonia"]), len(sel["pneumonia"]) + args.n_per_class))
    xs = x[[idx_all[k] for k in pick]]
    edges = np.stack([sobel(img[0].numpy()) for img in xs])

    maps = {"trained": {v: cached[v][pick] for v in VARIANTS}}
    torch.manual_seed(cfg["seed"])
    rnd = copy.deepcopy(model)
    for name, parts in LEVELS:
        for part in parts:
            reinit(getattr(rnd.backbone, part))
        rnd.eval()
        maps[name] = {}
        for v in VARIANTS:
            maps[name][v] = explain(rnd, xs, v)["attr"].numpy()
        print(f"  randomised up to {name}: maps recomputed", flush=True)

    levels = ["trained"] + [n for n, _ in LEVELS]
    res = {v: {lvl: {} for lvl in levels} for v in VARIANTS}
    for v in VARIANTS:
        for lvl in levels:
            a = maps[lvl][v]
            t = maps["trained"][v]
            res[v][lvl] = {
                "spearman_signed_vs_trained": float(np.mean([rho(a[j], t[j]) for j in range(len(a))])),
                "spearman_abs_vs_trained": float(np.mean([rho(np.abs(a[j]), np.abs(t[j])) for j in range(len(a))])),
                "spearman_abs_vs_sobel_edges": float(np.mean([rho(np.abs(a[j]), edges[j]) for j in range(len(a))])),
            }

    out_dir = ROOT / "report" / "figures" / "sanity"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sanity_summary.json").write_text(json.dumps({"model_version": mv.version, "n_images": len(pick),
                                                             "levels": levels, "results": res}, indent=2))

    colors = {"occ16": "#1f77b4", "occ32": "#17becf", "ig_black": "#d62728", "ig_blur": "#ff7f0e"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in zip(axes, ("spearman_signed_vs_trained", "spearman_abs_vs_trained",
                                     "spearman_abs_vs_sobel_edges"),
                              ("similarity to the trained map (signed)", "similarity to the trained map (|attr|)",
                               "similarity to an edge detector (|attr| vs Sobel)"), strict=True):
        for v in VARIANTS:
            ax.plot(levels, [res[v][lvl][key] for lvl in levels], "o-", color=colors[v], label=VARIANT_LABELS[v])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("randomised from the top down to ...")
        ax.set_ylabel("mean Spearman")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Model-randomisation sanity check: a faithful map must stop resembling the trained one", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "sanity_curves.png", dpi=130)
    plt.close(fig)

    j = 0
    fig, axes = plt.subplots(len(VARIANTS), len(levels), figsize=(2.3 * len(levels), 2.4 * len(VARIANTS)))
    for r, v in enumerate(VARIANTS):
        for c, lvl in enumerate(levels):
            overlay(axes[r, c], xs[j], maps[lvl][v][j], f"{VARIANT_LABELS[v]}\n{lvl}")
    fig.suptitle(f"test #{idx_all[pick[j]]}: maps as the model is randomised from the top down", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "sanity_example.png", dpi=110)
    plt.close(fig)

    client = MlflowClient()
    for f in sorted(out_dir.iterdir()):
        mlflow_utils.log_to_version(client, mv, str(f), "explanations/sanity")
    for v in VARIANTS:
        print(v, {lvl: round(res[v][lvl]["spearman_abs_vs_trained"], 3) for lvl in levels},
              "| edges:", {lvl: round(res[v][lvl]["spearman_abs_vs_sobel_edges"], 3) for lvl in levels})


if __name__ == "__main__":
    main()
