"""Deletion curves on the toy model whose important pixels are known (see test_explainers.SquareModel)."""

import numpy as np
import torch

from tests.test_explainers import SquareModel
from x4.explainers import explain
from x4.faithfulness import FRACTIONS, audc, deletion_curve, random_scores, ranking_scores


def _setup():
    torch.manual_seed(0)
    model = SquareModel().eval()
    x = 0.3 + 0.6 * torch.rand(1, 1, 128, 128)
    return model, x


def test_curve_shape_and_endpoints():
    model, x = _setup()
    s = random_scores(x.shape, torch.Generator().manual_seed(0))
    c = deletion_curve(model, x, s, "black", "pneumonia", return_logits=True)
    assert c.shape == FRACTIONS.shape
    assert np.isclose(c[0], float(model(x)))           # nothing deleted = original logit
    assert np.isclose(c[-1], 0.0, atol=1e-4)           # everything black = logit 0 for this model


def test_faithful_ranking_beats_random_on_the_toy_model():
    model, x = _setup()
    attr = explain(model, x, "ig_black")["attr"]
    g = torch.Generator().manual_seed(0)
    faithful = deletion_curve(model, x, ranking_scores(attr, "pneumonia", g), "black", "pneumonia", return_logits=True)
    rand = deletion_curve(model, x, random_scores(x.shape, g), "black", "pneumonia", return_logits=True)
    # the square is 1/16 of the image: deleting the top ~6 % removes all the evidence
    assert faithful[2] < 0.05 * faithful[0]
    assert audc(faithful) < 0.2 * audc(rand)


def test_normal_target_uses_negative_attribution():
    attr = torch.tensor([[[[1.0, -2.0], [0.5, -0.1]]]])
    s = ranking_scores(attr, "normal")
    assert int(torch.argmax(s)) == 1                    # most negative attribution = top evidence for normal
