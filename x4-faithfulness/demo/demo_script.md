# Live demo script (about 5 minutes)

**Before the presentation** (once, while connected to the internet): start Docker Desktop, then
```powershell
cd x4-faithfulness
$env:GIT_SHA = git rev-parse --short HEAD
docker compose up -d
.\demo\demo.ps1          # checks that everything answers; run it again live if you want
```
Open 3 browser tabs: http://localhost:5000 (MLflow), http://localhost:8000 (demo page), `report/report.md`.

## 1. The model lives in the registry (1 min), MLflow tab
- Models → `pneumonia-classifier` → **v3 @champion**. Say: "Only versions that pass the quality gate get the alias.
  v1 and v2 failed the invariance test, so we fixed the augmentation instead of loosening the limits."
- Open the run → Metrics: `test_auc` 0.993. Artifacts: `explanations/` (every figure of the report, logged on the
  run of the version it explains), `governance/model_card.md`, `gate/gate_report.json`.

## 2. `/explain` live (2 min), demo tab
1. Test index `0` → **Explain** with IG, blurred baseline. Point at: prediction, **compute time** (~1 s), in-lung share.
2. Click **Compare all 4**. Say: "Same image, same model, four maps. Patch size changes details, IG's baseline changes
   the whole map, and occlusion and IG barely agree. That is why we don't show a doctor a single heatmap."
3. Show **async**: tick *async*, occlusion 16. A job id comes back and the result follows (~2 s); expensive
   explanations don't block the API.
4. Optional: upload `data/samples/test_0_pneumonia.png`.

## 3. The answers (2 min), report tab
- **Q1**: deletion curves. IG-blur is the steepest (AUDC 0.68 vs random 0.99), but occlusion looks more plausible
  (42% vs 36% in the lungs). Faithful ≠ plausible, and the ranking depends on how pixels are "removed".
- **Q2**: occlusion 16 vs 32 ρ = 0.71; IG black vs blur ρ = 0.09; occlusion vs IG ≈ 0. Show two methods + settings.
- **Q3**: gallery of electrodes, wires and markers. Blurring outside the lungs flips 55% of normal X-rays to pneumonia:
  the model uses context. That check is now a behavioural test.

## If something breaks
- API not ready: `docker compose logs api` (it waits for MLflow, ~20 s).
- Port busy: `docker compose down` then `docker compose up -d`.
- Fallback: `uv run uvicorn x4.serve:app --port 8000` (needs MLflow running).
