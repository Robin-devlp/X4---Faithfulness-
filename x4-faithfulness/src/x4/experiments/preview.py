"""Step 3 check: the four explanation variants on a few test X-rays, with timing and IG completeness.

    uv run python -m x4.experiments.preview --alias champion
Saves report/figures/explanations_preview_<alias>.png and logs it on the model version's run (explanations/preview/).
"""

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from mlflow import MlflowClient

from x4 import mlflow_utils
from x4.config import ROOT, load_config
from x4.data import load_split
from x4.explainers import VARIANTS, explain
from x4.viz import VARIANT_LABELS, overlay


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--n", type=int, default=4)
    args = ap.parse_args()

    cfg = load_config()
    model, mv = mlflow_utils.load_by_alias(cfg, args.alias)
    x, y = load_split("test", cfg["data_dir"], cfg["img_size"])
    with torch.no_grad():
        logits = model(x).squeeze(1)
    p = torch.sigmoid(logits)
    # half confidently-correct pneumonia, half correct normal (fixed choice: first ones in test order)
    pneu = [i for i in range(len(y)) if y[i] == 1 and p[i] > 0.5][: args.n // 2]
    norm = [i for i in range(len(y)) if y[i] == 0 and p[i] < 0.5][: args.n - len(pneu)]
    idx = pneu + norm
    xs = x[idx]

    results, timing = {}, {}
    for v in VARIANTS:
        out = explain(model, xs, v)
        results[v] = out
        timing[v] = out["seconds"] / len(idx)

    fig, axes = plt.subplots(len(idx), 1 + len(VARIANTS), figsize=(2.3 * (1 + len(VARIANTS)), 2.4 * len(idx)))
    for r, i in enumerate(idx):
        axes[r, 0].imshow(x[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title(f"test #{i}  y={'pneu' if y[i] else 'normal'}  p={p[i]:.2f}", fontsize=8)
        axes[r, 0].axis("off")
        for c, v in enumerate(VARIANTS, start=1):
            overlay(axes[r, c], x[i], results[v]["attr"][r], f"{VARIANT_LABELS[v]}  ({timing[v]:.2f}s)")
    fig.suptitle(f"{cfg['model_name']} v{mv.version} (@{args.alias}) - red = evidence for pneumonia, "
                 "blue = against", fontsize=10)
    fig.tight_layout()

    out_png = ROOT / "report" / "figures" / f"explanations_preview_{args.alias}.png"
    fig.savefig(out_png, dpi=130)
    plt.close(fig)

    # IG completeness: sum(attr) should equal logit(x) - logit(baseline). Report the baseline logits too:
    # a baseline the model already scores as pneumonia leaves almost nothing for IG to explain.
    from x4.explainers import blur_baseline

    with torch.no_grad():
        base_logits = {
            "ig_black": model(torch.zeros_like(xs)).squeeze(1),
            "ig_blur": model(blur_baseline(xs)).squeeze(1),
        }
    completeness = {}
    for v in ("ig_black", "ig_blur"):
        diff = logits[idx] - base_logits[v]
        completeness[v] = {
            "logit_x": [round(float(t), 3) for t in logits[idx]],
            "logit_baseline": [round(float(t), 3) for t in base_logits[v]],
            "logit_difference_to_explain": [round(float(t), 3) for t in diff],
            "abs_delta": [round(float(t), 4) for t in results[v]["delta"].abs()],
        }
    summary = {"images": idx, "seconds_per_image": timing, "ig_completeness": completeness}
    print(json.dumps(summary, indent=2))

    client = MlflowClient()
    with tempfile.TemporaryDirectory() as tmp:
        js = Path(tmp) / "preview_summary.json"
        js.write_text(json.dumps(summary, indent=2))
        mlflow_utils.log_to_version(client, mv, str(out_png), "explanations/preview")
        mlflow_utils.log_to_version(client, mv, str(js), "explanations/preview")
    print("saved", out_png)


if __name__ == "__main__":
    main()
