"""Inference service with an /explain endpoint (X4 common requirement).

    uvicorn x4.serve:app --port 8000

Loads models:/<model_name>@<MODEL_ALIAS> (default @champion) from MLflow at startup.
SKIP_MODEL=1 starts without a model (CI smoke test, course 7).

Endpoints
  GET  /health              liveness + which model version is loaded
  POST /predict             p(pneumonia) for one X-ray
  POST /explain             heatmap for one X-ray + its computation time
                            method=ig (baseline black|blur) runs synchronously (~1.5 s on CPU)
                            method=occlusion (patch_size 16|32) can run in the background: run_async=true
  GET  /explain/{job_id}    result of a background explanation
  GET  /                    demo page
Input: an uploaded image (PNG/JPG, converted to 128x128 grey) or test_index (image from the test split).
"""

import base64
import io
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated

import numpy as np
import torch
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image

from x4.config import load_config
from x4.explainers import explain as run_explainer
from x4.masks import lung_mask
from x4.plausibility import coarse, evidence, inside_share
from x4.viz import heatmap_png

CFG = load_config()
SIZE = CFG["img_size"]
MASK = lung_mask(SIZE)
STATE: dict = {"model": None, "version": None, "alias": os.environ.get("MODEL_ALIAS", "champion"), "test_x": None}
JOBS: dict[str, dict] = {}
_lock = Lock()

def _load_model_with_retry(tries: int = 30, wait: float = 2.0) -> None:
    from x4.mlflow_utils import load_by_alias

    last = None
    for _ in range(tries):
        try:
            model, mv = load_by_alias(CFG, STATE["alias"])
            STATE["model"], STATE["version"] = model, mv.version
            return
        except Exception as e:  # noqa: BLE001 - MLflow may still be starting; retry any error
            last = e
            time.sleep(wait)
    raise RuntimeError(f"could not load @{STATE['alias']} from MLflow: {last}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    if os.environ.get("SKIP_MODEL") != "1":
        _load_model_with_retry()
    yield


app = FastAPI(title="X4 pneumonia classifier with explanations", version="1.0", lifespan=lifespan)


# ---------------------------------------------------------------------------------------------------------------
def _variant(method: str, patch_size: int, baseline: str) -> str:
    if method == "occlusion":
        if patch_size not in (16, 32):
            raise HTTPException(422, "patch_size must be 16 or 32")
        return f"occ{patch_size}"
    if method == "ig":
        if baseline not in ("black", "blur"):
            raise HTTPException(422, "baseline must be 'black' or 'blur'")
        return f"ig_{baseline}"
    raise HTTPException(422, "method must be 'occlusion' or 'ig'")


def _image_from_upload(data: bytes) -> torch.Tensor:
    try:
        img = Image.open(io.BytesIO(data)).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    except Exception as e:
        raise HTTPException(400, f"cannot read the image: {e}") from e
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)[None, None]


def _image_from_test_index(i: int) -> torch.Tensor:
    if STATE["test_x"] is None:
        from x4.data import load_split

        try:
            STATE["test_x"], _ = load_split("test", CFG["data_dir"], SIZE)
        except Exception as e:
            raise HTTPException(503, f"test split not available: {e}") from e
    n = len(STATE["test_x"])
    if not 0 <= i < n:
        raise HTTPException(422, f"test_index must be in [0, {n - 1}]")
    return STATE["test_x"][i : i + 1]


async def _get_input(file: UploadFile | None, test_index: int | None) -> torch.Tensor:
    if file is not None:
        return _image_from_upload(await file.read())
    if test_index is not None:
        return _image_from_test_index(test_index)
    raise HTTPException(422, "send an image file or a test_index")


def _model():
    if STATE["model"] is None:
        raise HTTPException(503, "model not loaded")
    return STATE["model"]


def _png_b64(x: torch.Tensor) -> str:
    buf = io.BytesIO()
    Image.fromarray((x[0, 0].numpy() * 255).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _predict(x: torch.Tensor) -> dict:
    with torch.no_grad():
        p = float(torch.sigmoid(_model()(x)).item())
    return {"p_pneumonia": round(p, 4), "prediction": "pneumonia" if p > 0.5 else "normal"}


def _explain(x: torch.Tensor, variant: str) -> dict:
    model = _model()
    pred = _predict(x)
    with _lock:  # one explanation at a time: they use all CPU threads
        out = run_explainer(model, x, variant)
    attr = out["attr"][0].numpy()
    ev = evidence(attr, pred["prediction"])
    return {
        **pred,
        "model_version": STATE["version"],
        "variant": variant,
        "compute_time_ms": round(out["seconds"] * 1000, 1),
        "in_lung_share": round(inside_share(ev, MASK), 3),
        "heatmap_png_base64": base64.b64encode(heatmap_png(x[0], attr)).decode(),
        "input_png_base64": _png_b64(x),
        "attribution_32x32": np.round(coarse(attr, SIZE // 32), 5).tolist(),
        "note": "red = evidence for pneumonia, blue = against. Explanations are evidence, not proof.",
    }


# ---------------------------------------------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": STATE["model"] is not None, "model_alias": STATE["alias"],
            "model_version": STATE["version"]}


@app.post("/predict")
async def predict(file: Annotated[UploadFile | None, File()] = None,
                  test_index: Annotated[int | None, Form()] = None) -> dict:
    x = await _get_input(file, test_index)
    t0 = time.perf_counter()
    out = _predict(x)
    return {**out, "model_version": STATE["version"], "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.post("/explain")
async def explain_endpoint(
    background: BackgroundTasks,
    file: Annotated[UploadFile | None, File()] = None,
    test_index: Annotated[int | None, Form()] = None,
    method: Annotated[str, Form()] = "ig",
    patch_size: Annotated[int, Form()] = 16,
    baseline: Annotated[str, Form()] = "blur",
    run_async: Annotated[bool, Form()] = False,
) -> dict:
    variant = _variant(method, patch_size, baseline)
    x = await _get_input(file, test_index)
    _model()
    if not run_async:
        return _explain(x, variant)

    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "pending", "variant": variant, "submitted": time.time()}

    def work() -> None:
        JOBS[job_id]["status"] = "running"
        try:
            JOBS[job_id].update(status="done", result=_explain(x, variant))
        except Exception as e:  # noqa: BLE001 - report the failure to the client
            JOBS[job_id].update(status="failed", error=str(e))

    background.add_task(work)
    return {"job_id": job_id, "status": "pending", "poll": f"/explain/{job_id}"}


@app.get("/explain/{job_id}")
def explain_job(job_id: str) -> dict:
    if job_id not in JOBS:
        raise HTTPException(404, "unknown job_id")
    return {"job_id": job_id, **JOBS[job_id]}


@app.get("/", response_class=HTMLResponse)
def demo_page() -> str:
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
