"""Step 5 / report Q1 (plausibility) and Q2 (sensitivity to patch size and IG baseline).

    uv run python -m x4.experiments.run_plausibility_sensitivity --alias champion

Reuses the attribution maps cached by run_faithfulness (same 100 pneumonia + 100 normal test images).
Logged on the explained model version's run under explanations/plausibility/ and explanations/sensitivity/.
"""

import argparse
import json
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import torch
from mlflow import MlflowClient

from x4 import mlflow_utils
from x4.attr_cache import get_attributions, select_images
from x4.config import ROOT, load_config
from x4.data import load_split
from x4.explainers import VARIANTS
from x4.masks import area_fraction, lung_mask
from x4.plausibility import coarse, evidence, inside_share, similarity, top_k_inside
from x4.viz import VARIANT_LABELS, overlay

SHORT = {"occ16": "Occ16", "occ32": "Occ32", "ig_black": "IG-black", "ig_blur": "IG-blur"}


def mean_ci(v: np.ndarray, seed: int, n: int = 2000) -> tuple[float, float, float]:
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="champion")
    args = ap.parse_args()

    cfg = load_config()
    model, mv = mlflow_utils.load_by_alias(cfg, args.alias)
    x, y = load_split("test", cfg["data_dir"], cfg["img_size"])
    with torch.no_grad():
        p = torch.sigmoid(model(x)).squeeze(1)
    sel = select_images(y, p, cfg["faithfulness"]["n_per_class"], cfg["seed"])
    idx_all = sel["pneumonia"] + sel["normal"]
    attr = get_attributions(model, x, idx_all, mv.version)["attr"]
    target_of = {**{k: "pneumonia" for k in range(len(sel["pneumonia"]))},
                 **{k: "normal" for k in range(len(sel["pneumonia"]), len(idx_all))}}

    mask = lung_mask(cfg["img_size"])
    chance = area_fraction(mask)
    pl_dir = ROOT / "report" / "figures" / "plausibility"
    se_dir = ROOT / "report" / "figures" / "sensitivity"
    pl_dir.mkdir(parents=True, exist_ok=True)
    se_dir.mkdir(parents=True, exist_ok=True)

    # ---- plausibility -------------------------------------------------------------------------------------
    share = {v: np.array([inside_share(evidence(attr[v][k], target_of[k]), mask) for k in target_of]) for v in VARIANTS}
    top10 = {v: np.array([top_k_inside(evidence(attr[v][k], target_of[k]), mask) for k in target_of]) for v in VARIANTS}
    pl = {"mask_area_fraction (chance level)": chance, "by_variant": {}}
    for v in VARIANTS:
        pl["by_variant"][v] = {}
        for t in ("pneumonia", "normal", "all"):
            ks = [k for k in target_of if t in ("all", target_of[k])]
            m1, lo1, hi1 = mean_ci(share[v][ks], cfg["seed"])
            m2, lo2, hi2 = mean_ci(top10[v][ks], cfg["seed"])
            pl["by_variant"][v][t] = {"inside_share": [m1, lo1, hi1], "top10_inside": [m2, lo2, hi2]}
    (pl_dir / "plausibility_summary.json").write_text(json.dumps(pl, indent=2))
    np.savez_compressed(ROOT / "data" / "results" / f"plausibility_v{mv.version}.npz",
                        idx=np.array(idx_all), **{f"share_{v}": share[v] for v in VARIANTS},
                        **{f"top10_{v}": top10[v] for v in VARIANTS})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (key, title) in zip(axes, (("inside_share", "Share of positive evidence inside the lungs"),
                                       ("top10_inside", "Share of the top-10 % pixels inside the lungs")), strict=True):
        w = 0.38
        for j, t in enumerate(("pneumonia", "normal")):
            vals = [pl["by_variant"][v][t][key] for v in VARIANTS]
            xs = np.arange(len(VARIANTS)) + (j - 0.5) * w
            ax.bar(xs, [m for m, _, _ in vals], w, yerr=np.array([[m - lo, hi - m] for m, lo, hi in vals]).T,
                   capsize=3, label=f"{t} images", color=["#c0392b", "#2c7fb8"][j], alpha=0.85)
        ax.axhline(chance, color="k", ls="--", lw=1, label=f"chance = mask area ({chance:.0%})")
        ax.set_xticks(range(len(VARIANTS)), [SHORT[v] for v in VARIANTS])
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle(f"Plausibility, {cfg['model_name']} v{mv.version} (95 % bootstrap CI)")
    fig.tight_layout()
    fig.savefig(pl_dir / "plausibility_bars.png", dpi=130)
    plt.close(fig)

    # ---- sensitivity: map-to-map similarity ---------------------------------------------------------------
    pairs = list(combinations(VARIANTS, 2))
    sim = {f"{a}|{b}": [similarity(attr[a][k], attr[b][k], target_of[k]) for k in target_of] for a, b in pairs}
    # same comparison on a 16x16 grid (8x8 blocks averaged): removes the pixel-noise vs patch-blur difference
    sim_coarse = {f"{a}|{b}": [similarity(coarse(attr[a][k]), coarse(attr[b][k]), target_of[k]) for k in target_of]
                  for a, b in pairs}
    se = {}
    for key, lst in sim.items():
        se[key] = {}
        for metric in ("spearman", "iou_top10"):
            m, lo, hi = mean_ci(np.array([d[metric] for d in lst]), cfg["seed"])
            se[key][metric] = [m, lo, hi]
            mc, loc, hic = mean_ci(np.array([d[metric] for d in sim_coarse[key]]), cfg["seed"])
            se[key][f"{metric}_coarse16"] = [mc, loc, hic]
    (se_dir / "sensitivity_summary.json").write_text(json.dumps(se, indent=2))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6))
    axes = axes.ravel()
    names = list(VARIANTS)
    for ax, metric, title in zip(axes, ("spearman", "iou_top10", "spearman_coarse16", "iou_top10_coarse16"),
                                 ("Spearman, pixel level", "IoU top-10 %, pixel level",
                                  "Spearman, 16x16 grid", "IoU top-10 %, 16x16 grid"), strict=True):
        mat = np.eye(len(names))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j:
                    key = f"{a}|{b}" if f"{a}|{b}" in se else f"{b}|{a}"
                    mat[i, j] = se[key][metric][0]
        im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), [SHORT[n] for n in names])
        ax.set_yticks(range(len(names)), [SHORT[n] for n in names])
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        color="w" if mat[i, j] < 0.6 else "k", fontsize=9)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"How similar are the maps? (mean over {len(target_of)} test images, 1 = identical)")
    fig.tight_layout()
    fig.savefig(se_dir / "similarity_matrix.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("spearman", "iou_top10"), strict=True):
        data = [[d[metric] for d in sim[f"{a}|{b}"]] for a, b in pairs]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(pairs) + 1), [f"{SHORT[a]}\nvs\n{SHORT[b]}" for a, b in pairs], fontsize=8)
        ax.set_ylim(-0.2 if metric == "spearman" else 0, 1)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(metric.replace("_", " "), fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("Per-image similarity between explanation variants")
    fig.tight_layout()
    fig.savefig(se_dir / "similarity_boxplots.png", dpi=130)
    plt.close(fig)

    # example grid: 3 pneumonia + 3 normal, the four maps with the lung mask contour
    rng = np.random.default_rng(cfg["seed"])
    ex = sorted(rng.choice(len(sel["pneumonia"]), 3, replace=False).tolist()) + \
        sorted((len(sel["pneumonia"]) + rng.choice(len(sel["normal"]), 3, replace=False)).tolist())
    fig, axes = plt.subplots(len(ex), 5, figsize=(12, 2.5 * len(ex)))
    for r, k in enumerate(ex):
        i = idx_all[k]
        axes[r, 0].imshow(x[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[r, 0].contour(mask, levels=[0.5], colors="lime", linewidths=0.8)
        axes[r, 0].set_title(f"test #{i} ({target_of[k]}, p={p[i]:.2f})", fontsize=8)
        axes[r, 0].axis("off")
        for c, v in enumerate(VARIANTS, start=1):
            overlay(axes[r, c], x[i], attr[v][k],
                    f"{VARIANT_LABELS[v]}\nin lungs {share[v][k]:.0%}")
            axes[r, c].contour(mask, levels=[0.5], colors="lime", linewidths=0.6)
    fig.suptitle("Same image, four explanations (red = evidence for pneumonia, blue = against; green = lung mask)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(se_dir / "example_grid.png", dpi=120)
    plt.close(fig)

    # ---- MLflow -------------------------------------------------------------------------------------------
    client = MlflowClient()
    mask_png = ROOT / "report" / "figures" / "lung_mask.png"
    if mask_png.exists():
        mlflow_utils.log_to_version(client, mv, str(mask_png), "explanations/plausibility")
    for d, art in ((pl_dir, "explanations/plausibility"), (se_dir, "explanations/sensitivity")):
        for f in sorted(d.iterdir()):
            mlflow_utils.log_to_version(client, mv, str(f), art)
    for v in VARIANTS:
        client.log_metric(mv.run_id, f"plausibility_inside_share_{v}", pl["by_variant"][v]["all"]["inside_share"][0])
    for key, d in se.items():
        client.log_metric(mv.run_id, f"similarity_spearman_{key.replace('|', '_vs_')}", d["spearman"][0])

    print(f"chance level (mask area) = {chance:.3f}")
    for v in VARIANTS:
        b = pl["by_variant"][v]
        print(f"{v:9s} inside_share pneu={b['pneumonia']['inside_share'][0]:.3f} normal={b['normal']['inside_share'][0]:.3f}"
              f" | top10 pneu={b['pneumonia']['top10_inside'][0]:.3f} normal={b['normal']['top10_inside'][0]:.3f}")
    for key, d in se.items():
        print(f"{key:18s} spearman={d['spearman'][0]:.3f} [{d['spearman'][1]:.3f},{d['spearman'][2]:.3f}]"
              f"  iou_top10={d['iou_top10'][0]:.3f} | 16x16 grid: spearman={d['spearman_coarse16'][0]:.3f}"
              f"  iou_top10={d['iou_top10_coarse16'][0]:.3f}")


if __name__ == "__main__":
    main()
