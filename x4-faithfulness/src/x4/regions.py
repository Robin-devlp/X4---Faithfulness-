"""Image regions used for the outside-the-lungs analysis (report Q3). 128 x 128 coordinates.

The regions are fixed, defined before looking at the results, and drawn in regions.png.
"""

import numpy as np

from x4.masks import lung_mask

BORDER = 10       # outer frame width in px (collimation edges, image borders)
CORNER = 28       # size of each corner square (where radiographers' L/R markers usually sit)


def region_masks(size: int = 128) -> dict[str, np.ndarray]:
    lungs = lung_mask(size)
    rr, cc = np.mgrid[0:size, 0:size]
    border = (rr < BORDER) | (rr >= size - BORDER) | (cc < BORDER) | (cc >= size - BORDER)
    corners = ((rr < CORNER) | (rr >= size - CORNER)) & ((cc < CORNER) | (cc >= size - CORNER))
    top = (rr < 24) & ~corners                       # neck, clavicles, shoulders
    bottom = (rr >= 104) & ~corners                  # diaphragm, abdomen
    mediastinum = (cc >= 56) & (cc < 72) & (rr >= 24) & (rr < 104)   # spine / heart between the lungs
    return {
        "lungs": lungs,
        "outside_lungs": ~lungs,
        "border_frame": border,
        "corners": corners,
        "top_neck_shoulders": top & ~lungs,
        "bottom_abdomen": bottom & ~lungs,
        "mediastinum": mediastinum & ~lungs,
    }


def blur_region(x, region: np.ndarray, sigma: float = 8.0):
    """Replace a region by the blurred image (keeps the local brightness, removes the detail)."""
    import torch

    from x4.explainers import blur_baseline

    m = torch.from_numpy(region).to(x.dtype)
    return x * (1 - m) + blur_baseline(x, sigma) * m
