"""Small helpers around the MLflow registry.

Rule of the project: every explanation figure/table is logged on the run of the model version it explains.
"""

import hashlib
import os
import subprocess
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion


def setup(cfg: dict) -> MlflowClient:
    mlflow.set_tracking_uri(cfg["mlflow_uri"])
    mlflow.set_experiment(cfg["experiment"])
    return MlflowClient()


def git_commit() -> str:
    if os.environ.get("GIT_SHA"):  # inside the Docker image there is no .git folder
        return os.environ["GIT_SHA"]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def dataset_md5(cfg: dict) -> str:
    """Fingerprint of the downloaded dataset file: which exact data a run was trained on (lineage)."""
    path = Path(cfg["data_dir"]) / f"pneumoniamnist_{cfg['img_size']}.npz"
    if not path.exists():
        return "missing"
    return hashlib.md5(path.read_bytes()).hexdigest()


def version_by_alias(client: MlflowClient, name: str, alias: str) -> ModelVersion | None:
    try:
        return client.get_model_version_by_alias(name, alias)
    except mlflow.exceptions.MlflowException:
        return None


def load_by_alias(cfg: dict, alias: str):
    """(model, ModelVersion) for models:/<name>@<alias>."""
    client = setup(cfg)
    mv = client.get_model_version_by_alias(cfg["model_name"], alias)
    model = mlflow.pytorch.load_model(f"models:/{cfg['model_name']}@{alias}", map_location="cpu")
    model.eval()
    return model, mv


def log_to_version(client: MlflowClient, mv: ModelVersion, local_path: str, artifact_dir: str) -> None:
    """Attach a file to the run that produced this model version."""
    client.log_artifact(mv.run_id, local_path, artifact_dir)
