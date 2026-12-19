"""Step 4 / report Q1: deletion curves for the four explanation variants and a random ranking.

    uv run python -m x4.experiments.run_faithfulness --alias champion

Two directions:
* pneumonia images: delete the pixels ranked as pneumonia evidence, track p(pneumonia)   (as in the subject)
* normal images:    delete the pixels ranked as evidence against pneumonia, track p(normal)  (mirrored test)
Three removal values (blur, black, grey), because the result depends on what "removed" means.
Everything is logged on the explained model version's run under explanations/faithfulness/.
"""

import argparse
import json
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import torch
from mlflow import MlflowClient
from scipy.special import expit
from scipy.stats import wilcoxon

from x4 import mlflow_utils
from x4.attr_cache import get_attributions, select_images
from x4.config import ROOT, load_config
from x4.data import load_split
from x4.explainers import VARIANTS
from x4.faithfulness import FRACTIONS, audc, deletion_curve, random_scores, ranking_scores
from x4.viz import VARIANT_LABELS

METHODS = [*VARIANTS, "random"]
LABELS = {**VARIANT_LABELS, "random": "Random ranking"}
COLORS = {"occ16": "#1f77b4", "occ32": "#17becf", "ig_black": "#d62728", "ig_blur": "#ff7f0e", "random": "#7f7f7f"}


def bootstrap_ci(v: np.ndarray, n: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--n", type=int, default=None, help="override images per class (quick dry run)")
    args = ap.parse_args()

    cfg = load_config()
    fc = cfg["faithfulness"]
    if args.n:
        fc["n_per_class"] = args.n
    model, mv = mlflow_utils.load_by_alias(cfg, args.alias)
    x, y = load_split("test", cfg["data_dir"], cfg["img_size"])
    with torch.no_grad():
        p = torch.sigmoid(model(x)).squeeze(1)

    sel = select_images(y, p, fc["n_per_class"], cfg["seed"])
    idx_all = sel["pneumonia"] + sel["normal"]
    cache = get_attributions(model, x, idx_all, mv.version)
    pos = {i: k for k, i in enumerate(idx_all)}

    curves, logit_curves = {}, {}  # [target][removal][method] -> (N, 21)
    for target in ("pneumonia", "normal"):
        curves[target], logit_curves[target] = {}, {}
        for removal in fc["removals"]:
            c = {m: [] for m in METHODS}
            lc = {m: [] for m in METHODS}
            for n_done, i in enumerate(sel[target]):
                x1 = x[i : i + 1]
                for m in VARIANTS:
                    a = torch.from_numpy(cache["attr"][m][pos[i] : pos[i] + 1])
                    g = torch.Generator().manual_seed(cfg["seed"] * 100_000 + i)
                    s = ranking_scores(a, target, g)
                    logit = deletion_curve(model, x1, s, removal, target, return_logits=True)
                    lc[m].append(logit)
                    c[m].append(expit(logit))  # probability = sigmoid(logit): one forward pass for both
                rl = []
                for k in range(fc["random_seeds"]):
                    g = torch.Generator().manual_seed(cfg["seed"] * 100_000 + i * 10 + k)
                    s = random_scores(x1.shape, g)
                    rl.append(deletion_curve(model, x1, s, removal, target, return_logits=True))
                c["random"].append(np.mean(expit(np.stack(rl)), axis=0))
                lc["random"].append(np.mean(rl, axis=0))
                if (n_done + 1) % 20 == 0:
                    print(f"  deletion {target}/{removal}: {n_done + 1}/{len(sel[target])}", flush=True)
            curves[target][removal] = {m: np.stack(v) for m, v in c.items()}
            logit_curves[target][removal] = {m: np.stack(v) for m, v in lc.items()}

    # ---- statistics ---------------------------------------------------------------------------------------
    summary = {"model_version": mv.version, "images": sel, "fractions": FRACTIONS.tolist(),
               "seconds_per_image": cache["seconds_per_image"], "audc": {}, "wilcoxon": {}}
    rows = []
    for target, by_removal in curves.items():
        for removal, by_method in by_removal.items():
            key = f"{target}/{removal}"
            a = {m: np.array([audc(cv) for cv in by_method[m]]) for m in METHODS}
            summary["audc"][key] = {}
            for m in METHODS:
                lo, hi = bootstrap_ci(a[m], fc["bootstrap"], cfg["seed"])
                summary["audc"][key][m] = {"mean": float(a[m].mean()), "ci95": [lo, hi]}
                rows.append((target, removal, m, a[m].mean(), lo, hi))
            summary["wilcoxon"][key] = {}
            for m1, m2 in combinations(METHODS, 2):
                d = a[m1] - a[m2]
                pval = float(wilcoxon(a[m1], a[m2]).pvalue) if np.any(d != 0) else 1.0
                summary["wilcoxon"][key][f"{m1} vs {m2}"] = {"mean_diff": float(d.mean()), "p": pval}

    out_dir = ROOT / "report" / "figures" / "faithfulness"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "data" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        res_dir / f"deletion_curves_v{mv.version}.npz",
        **{f"{t}__{r}__{m}": curves[t][r][m] for t in curves for r in curves[t] for m in METHODS},
        **{f"logit__{t}__{r}__{m}": logit_curves[t][r][m] for t in curves for r in curves[t] for m in METHODS},
    )
    (out_dir / "faithfulness_summary.json").write_text(json.dumps(summary, indent=2))

    lines = ["| images | removal | method | AUDC (mean) | 95% CI |", "|---|---|---|---|---|"]
    lines += [f"| {t} | {r} | {LABELS[m]} | {mean:.3f} | [{lo:.3f}, {hi:.3f}] |" for t, r, m, mean, lo, hi in rows]
    (out_dir / "audc_table.md").write_text("\n".join(lines) + "\n")

    # ---- figures -----------------------------------------------------------------------------------------
    pct = FRACTIONS * 100
    for kind, data, ylab in (("prob", curves, "p(explained class)"), ("logit", logit_curves, "logit (explained class)")):
        fig, axes = plt.subplots(2, len(fc["removals"]), figsize=(5 * len(fc["removals"]), 8), sharex=True)
        for r_i, target in enumerate(("pneumonia", "normal")):
            for c_i, removal in enumerate(fc["removals"]):
                ax = axes[r_i, c_i]
                for m in METHODS:
                    arr = data[target][removal][m]
                    mean, se = arr.mean(0), arr.std(0, ddof=1) / np.sqrt(len(arr))
                    lab = LABELS[m]
                    if kind == "prob":
                        lab += f" (AUDC {summary['audc'][f'{target}/{removal}'][m]['mean']:.2f})"
                    ax.plot(pct, mean, color=COLORS[m], lw=2 if m != "random" else 1.5,
                            ls="--" if m == "random" else "-", label=lab)
                    ax.fill_between(pct, mean - 1.96 * se, mean + 1.96 * se, color=COLORS[m], alpha=0.15)
                ax.set_title(f"{target} images ({len(sel[target])}) - removed pixels -> {removal}", fontsize=10)
                ax.set_xlabel("% of pixels deleted (most important first)")
                ax.set_ylabel(ylab.replace("explained class", target))
                ax.grid(alpha=0.3)
                ax.legend(fontsize=7)
        fig.suptitle(f"Deletion curves, {cfg['model_name']} v{mv.version} - lower / faster drop = more faithful",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / f"deletion_curves_{kind}.png", dpi=130)
        plt.close(fig)

    # ---- MLflow: attach everything to the explained model version -----------------------------------------
    client = MlflowClient()
    for f in sorted(out_dir.iterdir()):
        mlflow_utils.log_to_version(client, mv, str(f), "explanations/faithfulness")
    for key, d in summary["audc"].items():
        for m, s in d.items():
            client.log_metric(mv.run_id, f"audc_{key.replace('/', '_')}_{m}", s["mean"])

    print("\n".join(lines))
    print("timing (s/image):", json.dumps(cache["seconds_per_image"]))
    print("saved", out_dir)


if __name__ == "__main__":
    main()
