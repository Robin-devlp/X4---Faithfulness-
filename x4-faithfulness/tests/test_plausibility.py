import numpy as np

from x4.masks import area_fraction, lung_mask
from x4.plausibility import evidence, inside_share, similarity, top_k_inside


def test_mask_is_two_symmetric_lungs():
    m = lung_mask()
    assert m.shape == (128, 128) and 0.2 < area_fraction(m) < 0.4
    assert not m[:, 62:66].any()                    # the spine / mediastinum is outside
    assert m.sum() == m[:, ::-1].sum()              # left / right symmetric in size


def test_inside_share_and_chance_level():
    m = lung_mask()
    inside_only = np.where(m, 1.0, 0.0)
    assert inside_share(inside_only, m) == 1.0
    assert inside_share(np.ones((128, 128)), m) == area_fraction(m)   # uniform map = chance
    assert top_k_inside(inside_only + 1e-3 * np.random.default_rng(0).random((128, 128)), m) == 1.0


def test_evidence_sign_and_similarity():
    a = np.random.default_rng(0).normal(size=(1, 128, 128))
    assert (evidence(a, "normal") == -a).all()
    same = similarity(a, a, "pneumonia")
    assert np.isclose(same["spearman"], 1) and np.isclose(same["iou_top10"], 1)
    opposite = similarity(a, -a, "pneumonia")
    assert opposite["spearman"] < -0.99 and opposite["iou_top10"] == 0
