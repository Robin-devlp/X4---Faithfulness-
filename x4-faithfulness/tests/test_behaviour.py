"""Behavioural tests on the served model (course 7), derived from the explanation findings (report Q3).

They need the MLflow server and the dataset, so they are skipped when either is unavailable (e.g. in CI).
"""

import urllib.request
from pathlib import Path

import pytest

from x4.config import load_config

CFG = load_config()


def _mlflow_up() -> bool:
    try:
        with urllib.request.urlopen(CFG["mlflow_uri"] + "/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not (_mlflow_up() and (Path(CFG["data_dir"]) / "pneumoniamnist_128.npz").exists()),
    reason="needs the MLflow server and the downloaded dataset",
)


@pytest.fixture(scope="module")
def champion_and_test():
    from x4.data import load_split
    from x4.mlflow_utils import load_by_alias

    model, _ = load_by_alias(CFG, "champion")
    x, _ = load_split("test", CFG["data_dir"], CFG["img_size"])
    return model, x


@pytest.mark.parametrize("region", CFG["gate"]["regions"])
def test_blurring_non_lung_regions_does_not_change_the_answer(champion_and_test, region):
    from x4.gate import region_check

    model, x = champion_and_test
    res = region_check(model, x, [region])[f"blur_{region}"]
    assert res["flip_rate"] <= CFG["gate"]["invariance"]["max_flip_rate"]
    assert res["mean_abs_dprob"] <= CFG["gate"]["invariance"]["max_mean_abs_dprob"]
