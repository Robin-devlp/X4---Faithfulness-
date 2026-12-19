"""A fixed lung mask (the subject allows a fixed central mask instead of a per-image segmentation).

Two ellipses, one per lung, placed on the average PneumoniaMNIST training X-ray (see the overlay figure).
Image left = patient's right lung. Coordinates are for 128 x 128 images.
"""

import numpy as np

# (centre_row, centre_col, half_height, half_width) of each lung ellipse
LUNGS = ((62, 38, 36, 21), (62, 90, 36, 21))


def lung_mask(size: int = 128) -> np.ndarray:
    """Boolean (size, size) mask, True inside the lungs."""
    s = size / 128
    rr, cc = np.mgrid[0:size, 0:size]
    m = np.zeros((size, size), dtype=bool)
    for r0, c0, hr, hc in LUNGS:
        m |= ((rr - r0 * s) / (hr * s)) ** 2 + ((cc - c0 * s) / (hc * s)) ** 2 <= 1
    return m


def area_fraction(mask: np.ndarray) -> float:
    return float(mask.mean())
