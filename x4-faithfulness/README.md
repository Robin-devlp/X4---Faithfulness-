# X4 — How faithful is an explanation? (PneumoniaMNIST)

MLOps project (ESIB, Fall 2026), Part 3 Explainable AI.
Occlusion vs Integrated Gradients on a pneumonia classifier: deletion-curve faithfulness, lung-mask plausibility,
sensitivity to explanation settings, all tracked in MLflow and served through a FastAPI `/explain` endpoint.

## Setup
Requirements: Docker Desktop, [uv](https://docs.astral.sh/uv/).

```powershell
uv sync                       # Python 3.11 env with CPU-only torch (from uv.lock)
docker compose up -d mlflow   # MLflow tracking + registry on http://localhost:5000
```

## Reproducibility
- Dataset: PneumoniaMNIST, 128 px, official train/val/test split.
- Random seed: 42 (`configs/config.yaml`).
