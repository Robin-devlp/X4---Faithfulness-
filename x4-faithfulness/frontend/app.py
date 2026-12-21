"""Streamlit demo UI for the X4 /explain endpoint.

It only talks to the FastAPI service (API_URL); the model and the explanations run there.
    docker compose up -d   ->   http://localhost:8501
"""

import base64
import os
from pathlib import Path

import numpy as np
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
DATA = Path(os.environ.get("DATA_FILE", "data/pneumoniamnist_128.npz"))

VARIANTS = {
    "Integrated Gradients, blurred baseline": {"method": "ig", "baseline": "blur"},
    "Integrated Gradients, black baseline": {"method": "ig", "baseline": "black"},
    "Occlusion, 16 px patch": {"method": "occlusion", "patch_size": "16"},
    "Occlusion, 32 px patch": {"method": "occlusion", "patch_size": "32"},
}

st.set_page_config(page_title="X4 - How faithful is an explanation?", layout="wide")


@st.cache_data
def test_split() -> tuple[np.ndarray, np.ndarray] | None:
    """Test images and labels, only for display (the API reads its own copy)."""
    if not DATA.exists():
        return None
    d = np.load(DATA)
    return d["test_images"], d["test_labels"].reshape(-1)


def call(path: str, fields: dict, upload: bytes | None) -> dict:
    files = {"file": ("xray.png", upload, "image/png")} if upload else None
    r = requests.post(f"{API}{path}", data=fields, files=files, timeout=120)
    r.raise_for_status()
    return r.json()


def show_explanation(res: dict, title: str) -> None:
    st.markdown(f"**{title}**")
    st.image(base64.b64decode(res["heatmap_png_base64"]), use_container_width=True)
    st.markdown(f"Computation time: **{res['compute_time_ms']:.0f} ms**  \n"
                f"Evidence inside the lungs: **{res['in_lung_share']:.0%}**")


# ---- header ---------------------------------------------------------------------------------------------------
st.title("Where does the pneumonia model look, and can we trust it?")
try:
    health = requests.get(f"{API}/health", timeout=5).json()
    st.caption(f"API online - model `pneumonia-classifier` v{health['model_version']} (@{health['model_alias']})")
except requests.RequestException:
    st.error(f"The API is not reachable at {API}. Start it with `docker compose up -d`.")
    st.stop()

# ---- 1. input -------------------------------------------------------------------------------------------------
st.sidebar.header("1. Choose an X-ray")
source = st.sidebar.radio("Source", ["Test set image", "Upload my own"])
fields: dict = {}
upload = None
true_label = None
shown = None
if source == "Test set image":
    idx = st.sidebar.number_input("Test image number (0-623)", min_value=0, max_value=623, value=0, step=1)
    fields["test_index"] = str(idx)
    split = test_split()
    if split is not None:
        shown = split[0][idx]
        true_label = "pneumonia" if split[1][idx] == 1 else "normal"
else:
    f = st.sidebar.file_uploader("Chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if f is None:
        st.info("Upload an X-ray in the sidebar, or switch to a test set image.")
        st.stop()
    upload = f.getvalue()
    shown = upload

# ---- 2. prediction --------------------------------------------------------------------------------------------
pred = call("/predict", fields, upload)
left, right = st.columns([1, 2])
with left:
    st.subheader("2. The model's answer")
    if shown is not None:
        st.image(shown, caption="input X-ray", use_container_width=True)
    st.metric("Prediction", pred["prediction"].upper(), f"p(pneumonia) = {pred['p_pneumonia']:.3f}",
              delta_color="off")
    if true_label:
        ok = "correct" if true_label == pred["prediction"] else "WRONG"
        st.write(f"True label: **{true_label}** ({ok})")

# ---- 3. explanations ------------------------------------------------------------------------------------------
with right:
    st.subheader("3. Why? The explanation")
    choice = st.selectbox("Explanation method", list(VARIANTS))
    b1, b2 = st.columns(2)
    one = b1.button("Explain", type="primary", use_container_width=True)
    four = b2.button("Compare all 4 methods", use_container_width=True)
    st.caption("Red = evidence for pneumonia, blue = against. Explanations are evidence, not proof.")

    if one:
        with st.spinner("computing..."):
            show_explanation(call("/explain", {**fields, **VARIANTS[choice]}, upload), choice)

# the comparison uses the full page width (Streamlit allows only one level of nested columns)
if four:
    st.subheader("All four explanations of this X-ray")
    cols = st.columns(4)
    for col, (name, params) in zip(cols, VARIANTS.items(), strict=True):
        with col, st.spinner(name):
            show_explanation(call("/explain", {**fields, **params}, upload), name)
    st.warning("Same X-ray, same model, four different maps: the choice of method and settings changes "
               "the picture. That is why a doctor should never be shown a single heatmap as *the* answer.")
