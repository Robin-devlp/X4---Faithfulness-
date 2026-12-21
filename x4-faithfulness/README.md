# X4: How faithful is an explanation? (PneumoniaMNIST)

MLOps project (ESIB, Fall 2026), Part 3 Explainable AI.
Occlusion vs Integrated Gradients on a pneumonia classifier: deletion-curve faithfulness, lung-mask plausibility,
sensitivity to explanation settings, a sanity check and an outside-the-lungs analysis. Everything is tracked in MLflow
and served through a FastAPI `/explain` endpoint.

- **Report:** [report/report.md](report/report.md) (answers Q1–Q3 with figures)
- **Model card:** [report/model_card.md](report/model_card.md)
- **Live demo:** Streamlit UI at http://localhost:8501 (API docs at http://localhost:8000/docs)

## Reproducibility
- Dataset: PneumoniaMNIST, 128 px, **official train/val/test split** (4,708 / 524 / 624), downloaded by `medmnist` into `data/`.
- **Random seed: 42** (`configs/config.yaml`; all settings live there).
- CPU only. Python 3.11 + CPU torch wheels pinned in `uv.lock`.

## Quick start (demo, about 2 minutes once the images exist)
Requirements: Docker Desktop and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync                                   # local env (tests, training, experiments)
$env:GIT_SHA = git rev-parse --short HEAD # image tag = commit
docker compose up -d --build              # MLflow :5000 + API :8000 + Streamlit UI :8501
```
- MLflow UI: http://localhost:5000 → Models → `pneumonia-classifier` → v3 `@champion`
- **Demo UI: http://localhost:8501**: pick a test X-ray or upload one, see the prediction, then *Explain* or *Compare all 4 methods*
- API docs: http://localhost:8000/docs (a plain demo page is also served at http://localhost:8000)

The API loads `models:/pneumonia-classifier@champion` at start-up, so a model must be trained first (below).

## Full pipeline (run in this order)
```powershell
docker compose up -d mlflow
uv run python -m x4.train --arch resnet18        # train, log, register, gate (AUC) → @champion (about 20 min)
uv run python -m x4.train --arch small_cnn       # optional comparison model
uv run python -m x4.experiments.preview --alias champion
uv run python -m x4.experiments.run_faithfulness --alias champion            # deletion curves, AUDC
uv run python -m x4.experiments.run_plausibility_sensitivity --alias champion
uv run python -m x4.experiments.run_outside_lungs --alias champion
uv run python -m x4.experiments.run_sanity --alias champion
uv run python -m x4.model_card --alias champion  # model card → MLflow
```
Each script writes figures to `report/figures/` and logs them **on the run of the model version it explains**
(`explanations/<experiment>/`). Attributions are cached in `data/cache/` so reruns are fast.
The same jobs can run inside Docker: `docker compose --profile jobs run jobs x4.experiments.run_faithfulness --alias champion`.

## API
| endpoint | what it does |
|---|---|
| `GET /health` | status + loaded model version |
| `POST /predict` | `file` (PNG) or `test_index` → p(pneumonia) |
| `POST /explain` | `file` or `test_index`, `method=ig\|occlusion`, `baseline=black\|blur`, `patch_size=16\|32`, `run_async=true\|false` → heatmap (base64 PNG), 32×32 attribution, in-lung share, **compute_time_ms**, model version |
| `GET /explain/{job_id}` | result of an async explanation |

```powershell
curl.exe -X POST localhost:8000/explain -F test_index=0 -F method=ig -F baseline=blur
```

## Tests and quality
```powershell
uv run ruff check .
uv run pytest            # data contract, explainers (toy model), faithfulness, API (fake model)
```
CI (`../.github/workflows/ci.yml`, at the repo root): ruff → pytest → docker build → `/health` smoke test.

## Layout
```
configs/config.yaml         all settings (seed, epochs, patch sizes, IG steps, gate)
src/x4/                     data, model, train, gate, explainers, faithfulness, plausibility, masks, regions, serve, model_card
src/x4/experiments/         one script per report question
tests/                      pytest suite
report/                     report.md, model card, figures/
frontend/                   Streamlit demo UI (calls the API)
Dockerfile, docker-compose.yml
```
