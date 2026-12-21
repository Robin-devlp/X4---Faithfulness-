"""API tests with a fake model (course 7): no MLflow, no dataset, a few seconds."""

import io
import os

os.environ["SKIP_MODEL"] = "1"

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from tests.test_explainers import SquareModel
from x4 import serve


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(serve.STATE, "model", SquareModel().eval())
    monkeypatch.setitem(serve.STATE, "version", "test")
    monkeypatch.setitem(serve.STATE, "test_x", torch.rand(5, 1, 128, 128))
    with TestClient(serve.app) as c:
        yield c


def _png(size=(200, 160)) -> bytes:
    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(0).random(size) * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_with_upload_any_size(client):
    r = client.post("/predict", files={"file": ("x.png", _png(), "image/png")})
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["p_pneumonia"] <= 1 and j["prediction"] in ("pneumonia", "normal")


@pytest.mark.parametrize("method,extra", [("ig", {"baseline": "blur"}), ("ig", {"baseline": "black"}),
                                         ("occlusion", {"patch_size": "32"})])
def test_explain_sync_schema(client, method, extra):
    r = client.post("/explain", data={"test_index": "2", "method": method, **extra})
    assert r.status_code == 200, r.text
    j = r.json()
    for key in ("prediction", "p_pneumonia", "model_version", "variant", "compute_time_ms", "in_lung_share",
                "heatmap_png_base64", "input_png_base64", "attribution_32x32"):
        assert key in j
    assert j["compute_time_ms"] > 0
    assert np.array(j["attribution_32x32"]).shape == (32, 32)


def test_explain_async_job(client):
    r = client.post("/explain", data={"test_index": "0", "method": "occlusion", "patch_size": "16", "run_async": "true"})
    assert r.status_code == 200
    job = r.json()["job_id"]
    s = client.get(f"/explain/{job}").json()   # TestClient runs background tasks before returning
    assert s["status"] == "done" and s["result"]["variant"] == "occ16"


@pytest.mark.parametrize("data,code", [
    ({"test_index": "0", "method": "gradcam"}, 422),
    ({"test_index": "0", "method": "occlusion", "patch_size": "8"}, 422),
    ({"test_index": "99"}, 422),
    ({"method": "ig"}, 422),
])
def test_bad_requests(client, data, code):
    assert client.post("/explain", data=data).status_code == code


def test_unknown_job_and_demo_page(client):
    assert client.get("/explain/nope").status_code == 404
    r = client.get("/")
    assert r.status_code == 200 and "Compare all 4" in r.text
