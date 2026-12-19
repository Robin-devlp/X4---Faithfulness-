"""Data contract for PneumoniaMNIST 128 px (course 7: write down what valid data means).

Skipped when the dataset has not been downloaded yet (e.g. in a fresh CI runner).
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from x4.config import load_config
from x4.data import load_arrays

CFG = load_config()
NPZ = Path(CFG["data_dir"]) / "pneumoniamnist_128.npz"
pytestmark = pytest.mark.skipif(not NPZ.exists(), reason="PneumoniaMNIST not downloaded")

EXPECTED = {"train": 4708, "val": 524, "test": 624}
# Known property of the official split, documented in the datasheet: 8 images are in both train and val.
KNOWN_TRAIN_VAL_OVERLAP = 8


@pytest.fixture(scope="module")
def splits():
    return {s: load_arrays(s, CFG["data_dir"], CFG["img_size"]) for s in EXPECTED}


def _hashes(x: np.ndarray) -> set[str]:
    return {hashlib.md5(im.tobytes()).hexdigest() for im in x}


@pytest.mark.parametrize("split", list(EXPECTED))
def test_split_size_shape_and_labels(splits, split):
    x, y = splits[split]
    assert len(x) == len(y) == EXPECTED[split]
    assert x.shape[1:] == (128, 128) and x.dtype == np.uint8
    assert set(np.unique(y)) == {0, 1}, "both classes must be present"
    assert 0.5 < y.mean() < 0.8, "pneumonia share far from the reference split"


def test_no_test_leakage(splits):
    test = _hashes(splits["test"][0])
    assert not (_hashes(splits["train"][0]) & test), "a test image also appears in train"
    assert not (_hashes(splits["val"][0]) & test), "a test image also appears in val"


def test_train_val_overlap_is_the_known_one(splits):
    overlap = _hashes(splits["train"][0]) & _hashes(splits["val"][0])
    assert len(overlap) <= KNOWN_TRAIN_VAL_OVERLAP
