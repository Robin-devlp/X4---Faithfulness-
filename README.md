# X4: How faithful is an explanation? (PneumoniaMNIST)

MLOps project, ESIB – USJ, Fall 2026. Instructor: Antoine Samaha.
Team: Robin Ghassibeh, Christopher Kraichati, Jean Majdalani.

A ResNet18 detects pneumonia on chest X-rays (test AUC 0.993). We explain it with **Occlusion** (16 and 32 px patches)
and **Integrated Gradients** (black and blurred baselines). Then we test the heatmaps: is each one faithful
(deletion curve), plausible (share inside the lungs) and stable, and does the model look outside the lungs?

## What is in this repo
| Path | What it is |
|---|---|
| `X4_Report.docx` | The report (answers Q1–Q3 with figures) |
| `X4_Presentation.pptx` | The slides, with speaker notes |
| `x4-faithfulness/` | The code: training, explanations, experiments, MLflow, FastAPI `/explain`, Streamlit demo, Docker |

## Run the demo
Needs Docker Desktop and [uv](https://docs.astral.sh/uv/).
```powershell
cd x4-faithfulness
uv sync
docker compose up -d mlflow
uv run python -m x4.train --arch resnet18    # downloads the data, trains and registers the model (about 20 min on CPU)
docker compose up -d --build                 # MLflow :5000, API :8000, demo :8501
```
Open http://localhost:8501, pick an X-ray, then click **Explain** or **Compare all 4 methods**.

Full steps (experiments, tests, API) are in [x4-faithfulness/README.md](x4-faithfulness/README.md).
