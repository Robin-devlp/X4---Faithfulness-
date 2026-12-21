"""Load the project configuration (configs/config.yaml). Environment variables override a few keys:

MLFLOW_TRACKING_URI -> mlflow_uri (e.g. http://mlflow:5000 inside Docker Compose)
"""

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["data_dir"] = str((ROOT / cfg["data_dir"]).resolve())
    cfg["mlflow_uri"] = os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow_uri"])
    return cfg
