"""Explainers checked on a toy model whose ground truth is known: it only looks at one 32x32 square."""

import pytest
import torch

from x4.explainers import VARIANTS, blur_baseline, explain

R0, R1 = 48, 80  # the only region the toy model uses


class SquareModel(torch.nn.Module):
    """logit = sum of the pixels inside the square. Linear, so IG is exact."""

    def __init__(self):
        super().__init__()
        w = torch.zeros(1, 1, 128, 128)
        w[..., R0:R1, R0:R1] = 1.0
        self.register_buffer("w", w)

    def forward(self, x):
        return (x * self.w).sum(dim=(1, 2, 3)).unsqueeze(1)


@pytest.fixture
def toy():
    torch.manual_seed(0)
    x = 0.3 + 0.6 * torch.rand(2, 1, 128, 128)  # brighter than the grey fill on average
    return SquareModel().eval(), x


def _inside_share(attr: torch.Tensor) -> float:
    a = attr.abs()
    return float(a[..., R0:R1, R0:R1].sum() / a.sum())


def test_four_variants_are_defined():
    assert set(VARIANTS) == {"occ16", "occ32", "ig_black", "ig_blur"}


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_shape_and_timing(toy, variant):
    model, x = toy
    out = explain(model, x, variant)
    assert out["attr"].shape == x.shape
    assert out["seconds"] > 0


@pytest.mark.parametrize("variant", ["ig_black", "ig_blur"])
def test_ig_finds_the_square_and_is_complete(toy, variant):
    model, x = toy
    out = explain(model, x, variant)
    assert _inside_share(out["attr"]) > 0.999           # nothing outside the square
    assert out["delta"].abs().max() < 1e-2               # completeness: sum(attr) = f(x) - f(baseline)


@pytest.mark.parametrize("variant", ["occ16", "occ32"])
def test_occlusion_finds_the_square(toy, variant):
    model, x = toy
    attr = explain(model, x, variant)["attr"]
    assert attr[..., :24, :24].abs().max() == 0          # far corner: hiding it changes nothing
    assert attr[..., 60:68, 60:68].mean() > 0            # centre of the square: real evidence
    assert _inside_share(attr) > 0.5


def test_blur_baseline_keeps_shape_and_range():
    x = torch.rand(3, 1, 128, 128)
    b = blur_baseline(x)
    assert b.shape == x.shape and b.min() >= 0 and b.max() <= 1
    assert b.std() < x.std()                             # it really is smoother
