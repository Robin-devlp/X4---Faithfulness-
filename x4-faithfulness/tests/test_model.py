"""Unit tests on the code around the model (no MLflow, no downloads)."""

import pytest
import torch

from x4.gate import auc_standard_error, invariance_check
from x4.model import build_model, predict_proba


@pytest.mark.parametrize("arch", ["resnet18", "small_cnn"])
def test_model_takes_raw_grayscale_and_returns_one_logit(arch):
    model = build_model(arch, pretrained=False).eval()
    x = torch.rand(3, 1, 128, 128)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (3, 1)
    p = predict_proba(model, x)
    assert p.shape == (3,) and ((p >= 0) & (p <= 1)).all()


def test_normalisation_is_inside_the_model():
    # A black image must be a valid input in raw pixel space (it is the IG black baseline).
    model = build_model("small_cnn").eval()
    with torch.no_grad():
        assert torch.isfinite(model(torch.zeros(1, 1, 128, 128))).all()


def test_auc_standard_error_shrinks_with_more_data():
    assert auc_standard_error(0.9, 400, 200) < auc_standard_error(0.9, 40, 20)
    assert 0 < auc_standard_error(0.95, 390, 234) < 0.02


def test_invariance_check_on_a_constant_model():
    class Constant(torch.nn.Module):
        def forward(self, x):
            return torch.ones(len(x), 1)

    out = invariance_check(Constant(), torch.rand(4, 1, 128, 128), {"brightness": 0.1, "rotation_deg": 5})
    assert all(v["mean_abs_dprob"] == 0 and v["flip_rate"] == 0 for v in out.values())
