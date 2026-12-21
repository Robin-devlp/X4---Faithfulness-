"""Step 6a / report Q3: where does attribution fall outside the lungs, and does the model really use it?

    uv run python -m x4.experiments.run_outside_lungs --alias champion

1. Rank the cached test images by the share of their evidence that lies OUTSIDE the lung mask; gallery of the
   worst cases, with the share per region (borders, corners with L/R markers, neck/shoulders, abdomen).
2. Causal check on the WHOLE test set: blur one region at a time and measure AUC, mean |dp| and flip rate.
   If a region outside the lungs changes the predictions, the model really uses it.
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score

from x4 import mlflow_utils
from x4.attr_cache import get_attributions, select_images
from x4.config import ROOT, load_config
from x4.data import load_split
from x4.model import predict_proba
from x4.plausibility import evidence, inside_share
from x4.regions import blur_region, region_masks
from x4.viz import overlay

GALLERY_VARIANTS = ("occ16", "ig_blur")   # the most plausible-looking and the most faithful method


def region_share(ev: np.ndarray, region: np.ndarray) -> float:
    pos = np.clip(ev.reshape(region.shape), 0, None)
    return float(pos[region].sum() / pos.sum()) if pos.sum() > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--n_gallery", type=int, default=12)
    args = ap.parse_args()

    cfg = load_config()
    model, mv = mlflow_utils.load_by_alias(cfg, args.alias)
    x, y = load_split("test", cfg["data_dir"], cfg["img_size"])
    p = predict_proba(model, x)
    sel = select_images(y, p, cfg["faithfulness"]["n_per_class"], cfg["seed"])
    idx_all = sel["pneumonia"] + sel["normal"]
    attr = get_attributions(model, x, idx_all, mv.version)["attr"]
    target = ["pneumonia"] * len(sel["pneumonia"]) + ["normal"] * len(sel["normal"])
    regions = region_masks(cfg["img_size"])
    out_dir = ROOT / "report" / "figures" / "outside_lungs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- regions figure --------------------------------------------------------------------------------------
    fig, axes = plt.subplots(1, len(regions), figsize=(2.2 * len(regions), 2.6))
    for ax, (name, r) in zip(axes, regions.items(), strict=True):
        ax.imshow(x[idx_all[0], 0], cmap="gray", vmin=0, vmax=1)
        ax.imshow(np.ma.masked_where(~r, r), cmap="autumn", alpha=0.45, vmin=0, vmax=1)
        ax.set_title(f"{name}\n{r.mean():.0%} of image", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "regions.png", dpi=120)
    plt.close(fig)

    # ---- 1. which images have most evidence outside the lungs? -----------------------------------------------
    per_image = []
    for k, i in enumerate(idx_all):
        row = {"test_index": i, "class": target[k], "p_pneumonia": float(p[i])}
        for v in GALLERY_VARIANTS:
            ev = evidence(attr[v][k], target[k])
            row[f"{v}_outside"] = 1 - inside_share(ev, regions["lungs"])
            for name in ("border_frame", "corners", "top_neck_shoulders", "bottom_abdomen", "mediastinum"):
                row[f"{v}_{name}"] = region_share(ev, regions[name])
        row["outside_mean"] = float(np.mean([row[f"{v}_outside"] for v in GALLERY_VARIANTS]))
        per_image.append(row)
    per_image.sort(key=lambda r: -r["outside_mean"])
    worst = per_image[: args.n_gallery]
    (out_dir / "outside_lungs_ranking.json").write_text(json.dumps(per_image, indent=2))

    area = {name: float(r.mean()) for name, r in regions.items()}
    avg = {f"{v}_{name}": float(np.nanmean([r[f"{v}_{name}"] for r in per_image]))
           for v in GALLERY_VARIANTS for name in ("border_frame", "corners", "top_neck_shoulders", "bottom_abdomen",
                                                  "mediastinum")}

    # two X-rays per row (X-ray + its two maps each), so the 12 cases fit on one report page
    per_row = 2
    panels = 1 + len(GALLERY_VARIANTS)
    n_rows = -(-len(worst) // per_row)
    fig, axes = plt.subplots(n_rows, per_row * panels, figsize=(2.1 * per_row * panels, 2.35 * n_rows))
    for ax in axes.ravel():
        ax.axis("off")
    for n, row in enumerate(worst):
        r_i, c0 = n // per_row, (n % per_row) * panels
        i = row["test_index"]
        k = idx_all.index(i)
        axes[r_i, c0].imshow(x[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[r_i, c0].contour(regions["lungs"], levels=[0.5], colors="lime", linewidths=0.7)
        axes[r_i, c0].set_title(f"test #{i} ({row['class']}, p={row['p_pneumonia']:.2f})", fontsize=7)
        for c, v in enumerate(GALLERY_VARIANTS, start=1):
            top_region = max(("border_frame", "corners", "top_neck_shoulders", "bottom_abdomen", "mediastinum"),
                             key=lambda n, v=v, row=row: row[f"{v}_{n}"])
            overlay(axes[r_i, c0 + c], x[i], attr[v][k],
                    f"{v}: {row[f'{v}_outside']:.0%} outside\nlargest: {top_region} "
                    f"({row[f'{v}_{top_region}']:.0%})")
            axes[r_i, c0 + c].title.set_fontsize(7)
            axes[r_i, c0 + c].contour(regions["lungs"], levels=[0.5], colors="lime", linewidths=0.6)
    fig.suptitle(f"{len(worst)} test images with the most evidence outside the lungs (green = lung mask)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_dir / "outside_lungs_gallery.png", dpi=110)
    plt.close(fig)

    # ---- 2. causal check: blur one region at a time on the whole test set ------------------------------------
    y_np = y.numpy().astype(int)
    base_auc = roc_auc_score(y_np, p.numpy())
    ablation = {"none": {"auc": base_auc, "mean_abs_dprob": 0.0, "flip_rate": 0.0, "area": 0.0}}
    for name, r in regions.items():
        pr = predict_proba(model, blur_region(x, r))
        ablation[name] = {
            "area": area[name],
            "auc": float(roc_auc_score(y_np, pr.numpy())),
            "mean_abs_dprob": float((pr - p).abs().mean()),
            "flip_rate": float(((pr > 0.5) != (p > 0.5)).float().mean()),
            "flip_rate_normal_to_pneumonia": float(((p <= 0.5) & (pr > 0.5)).float().sum() / (p <= 0.5).sum()),
            "flip_rate_pneumonia_to_normal": float(((p > 0.5) & (pr <= 0.5)).float().sum() / (p > 0.5).sum()),
        }
        print(f"blur {name:20s} area={area[name]:.0%}  AUC={ablation[name]['auc']:.4f}  "
              f"mean|dp|={ablation[name]['mean_abs_dprob']:.3f}  flips={ablation[name]['flip_rate']:.1%}", flush=True)

    names = [n for n in ablation if n != "none"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(names, [ablation[n]["auc"] for n in names], color="#4c72b0")
    axes[0].axhline(base_auc, color="k", ls="--", lw=1, label=f"no blur (AUC {base_auc:.3f})")
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_title("Test AUC when one region is blurred", fontsize=10)
    axes[0].legend(fontsize=8)
    axes[1].bar(names, [ablation[n]["flip_rate"] for n in names], color="#dd8452")
    axes[1].set_title("Share of test predictions that flip", fontsize=10)
    for ax in axes:
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"Causal check, all {len(y)} test images: blurring a region (sigma 8) and re-predicting", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "region_ablation.png", dpi=130)
    plt.close(fig)

    summary = {"model_version": mv.version, "region_area": area, "mean_evidence_share_by_region": avg,
               "worst_images": [r["test_index"] for r in worst], "region_ablation": ablation}
    (out_dir / "outside_lungs_summary.json").write_text(json.dumps(summary, indent=2))

    client = MlflowClient()
    for f in sorted(out_dir.iterdir()):
        mlflow_utils.log_to_version(client, mv, str(f), "explanations/outside_lungs")
    print("mean evidence share by region:", json.dumps(avg, indent=1))
    print("region area:", json.dumps(area))
    print("worst images:", summary["worst_images"])


if __name__ == "__main__":
    main()
