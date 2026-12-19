"""Plot helpers shared by the experiments and the API."""

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VARIANT_LABELS = {
    "occ16": "Occlusion 16x16",
    "occ32": "Occlusion 32x32",
    "ig_black": "IG, black baseline",
    "ig_blur": "IG, blurred baseline",
}


def to_np(t) -> np.ndarray:
    """(1, H, W) / (H, W) tensor or array -> (H, W) numpy."""
    a = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    return a.reshape(a.shape[-2], a.shape[-1])


def overlay(ax, img, attr, title: str = "", alpha: float = 0.55) -> None:
    """X-ray in grey + signed attribution (red = evidence for pneumonia, blue = against), symmetric scale."""
    img, attr = to_np(img), to_np(attr)
    m = np.percentile(np.abs(attr), 99) or 1e-12
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    ax.imshow(attr, cmap="RdBu_r", vmin=-m, vmax=m, alpha=alpha)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def heatmap_png(img, attr) -> bytes:
    """A single overlay as PNG bytes (used by /explain)."""
    fig, ax = plt.subplots(figsize=(3, 3), dpi=100)
    overlay(ax, img, attr)
    fig.tight_layout(pad=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()
