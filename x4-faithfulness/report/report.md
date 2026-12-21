# X4: How faithful is an explanation? (PneumoniaMNIST)

ESIB MLOps, Fall 2026, Part 3 Explainable AI. Repository: `x4-faithfulness/`. Seed 42, official MedMNIST split.

## 1. Setup in one paragraph

**Data.** PneumoniaMNIST at 128 px, official split: train 4,708 (74% pneumonia), val 524, test 624 (62.5%).
A data-contract test checks sizes, shapes, labels and duplicates (0 train/test overlap; 8 train/val duplicates).
**Model.** ResNet18 (ImageNet weights), fully fine-tuned on CPU for 6 epochs (20 min). Gray is expanded to 3 channels
and normalisation runs *inside* the model, so "black" and "removed" pixels are defined in raw pixel space.
Registered in MLflow as `pneumonia-classifier` **v3 @champion**: **test AUC 0.993**, accuracy 95.5%,
sensitivity 95.1%, specificity 96.2%. A **quality gate** moves the alias only if AUC ≥ 0.90, the model beats the
current champion by 2·SE, and invariance tests pass (brightness ±10%, rotation ±5°: < 5% flipped predictions).
Two earlier versions failed the gate (v1 small CNN: brightness flips 8%; v2 ResNet18: rotation flips 5.4%) and
were fixed with stronger augmentation instead of looser limits. A small CNN (v4, AUC 0.963) also failed on rotation and has no alias.
**Explanations** (Captum, target = the pneumonia **logit**):
Occlusion 16×16 (stride 8) and 32×32 (stride 16), grey fill = dataset mean;
Integrated Gradients (50 steps) with a **black** baseline and a **blurred** baseline (Gaussian σ = 8 px).
IG completeness error ≤ 0.2 logit on ~23-logit differences.
**Faithfulness.** Deletion curves on 100 correctly classified pneumonia + 100 normal test images: remove the top-ranked
pixels 5% at a time (21 points), track p(pneumonia); random ranking (3 seeds) as the reference.
"Removed" means replaced by the **blurred** image (main), **black** or **grey** (checks). Metric: area under the curve
(AUDC), bootstrap 95% CI, paired Wilcoxon. Pixels are ranked by evidence *for* the class
(for normal images, evidence *against* pneumonia), so a faithful map lowers the confidence of the class quickly.
**Plausibility.** Share of positive attribution inside a fixed central lung mask (two ellipses, 28.8% of the image =
the chance level).

Every figure and table below is logged on the MLflow run of v3 (`explanations/…`, plus `governance/model_card.md`
and `datasheet.md`).

![](figures/explanations_preview_champion.png)

## 2. Q1: Which method gives a steeper deletion curve, and is it also more plausible?

![](figures/faithfulness/deletion_curves_prob.png)

AUDC, lower = more faithful (mean, 95% CI). "Pneumonia" curves track p(pneumonia); "normal" curves track p(normal).

| removal → | pneumonia, blur | pneumonia, grey | normal, blur | normal, grey | normal, black |
|---|---|---|---|---|---|
| Occlusion 16 | 0.965 | **0.884** | 0.346 | 0.240 | 0.147 |
| Occlusion 32 | 0.978 | 0.928 | 0.343 | 0.300 | 0.228 |
| IG black | 0.990 | 0.985 | 0.712 | 0.324 | 0.051 |
| IG blur | **0.684** [0.61, 0.75] | 0.947 | **0.115** | **0.097** | 0.084 |
| Random | 0.989 | 0.993 | 0.593 | 0.290 | **0.044** |

**Answer.** With the main (blur) removal, **IG with a blurred baseline is by far the steepest**: for pneumonia images
it drops the AUDC from 0.99 (random) to 0.68 (p < 1e-17), for normal images from 0.59 to 0.12. Occlusion beats random,
but only slightly for pneumonia images. **IG with a black baseline is no better than random** (p = 0.86), and on
normal images it is *worse* than random.

Three facts limit this ranking:
1. **The metric favours the method whose "missing value" matches the removal.** With grey removal (= occlusion's own
   fill) Occlusion-16 wins on pneumonia images; with blur removal IG-blur wins. With black removal no method beats
   random on pneumonia images, and random wins on normal images.
2. **The model calls any featureless image pneumonia** (black, grey, blurred, noise: p > 0.99). Removing pixels therefore
   pushes *toward* pneumonia, so pneumonia curves stay near 1 (see the logit version,
   `deletion_curves_logit.png`, which is easier to read).
3. Faithfulness is always *relative to a removal choice*: we report all three.

**Is the steepest method also the most plausible? No.**

![](figures/plausibility/plausibility_bars.png)

| | share inside lungs (chance 28.8%) | top-10% pixels inside lungs |
|---|---|---|
| Occlusion 16 | **41.8%** | **56.5%** |
| Occlusion 32 | 38.8% | 55.4% |
| IG black | 32.4% | 33.9% |
| IG blur | 36.0% | 36.7% |

Occlusion maps look the most "medical" (most mass on the lungs), but IG-blur is the most faithful. IG maps are only a
little above chance: the gradients spread over the whole image, including borders and devices.
**A plausible-looking map is not evidence that the model uses what it shows.**

## 3. Q2: How much does the map change with patch size or IG baseline? Should a doctor see one heatmap?

![](figures/sensitivity/example_grid.png)

Agreement between maps on 200 images (Spearman ρ of all pixels; IoU of the top-10% pixels):

| pair | Spearman ρ | top-10% IoU |
|---|---|---|
| Occlusion 16 vs 32 | **0.71** | 0.33 |
| IG black vs IG blur | **0.09** | 0.13 |
| any Occlusion vs any IG | ≤ 0.01 (≤ 0.08 on a 16×16 grid) | 0.06–0.08 |

- **Patch size**: the same broad regions, but different detail. Only a third of the "hottest" pixels agree.
  32 px is 5× faster (0.6 s vs 2.8 s) but too coarse to point at a lesion.
- **IG baseline**: nearly *two different explanations*. The black baseline asks "why not a black image?" (which the
  model already calls pneumonia, logit +6.3), so it explains a contrast that is not clinically meaningful. The blurred
  baseline asks "why not this X-ray without fine texture?", a much better question for this model.
- **Occlusion vs IG**: almost no agreement at any scale.
- **Sanity check** (Adebayo et al. 2018; cascading re-initialisation of fc → layer4 → … → conv1, 20 images):
  occlusion maps become unrelated to the trained ones after layer4 (|attr| ρ ≈ 0.04–0.07), so they **pass**.
  IG-black is partial (ρ ≈ 0.31 after layer4). **IG-blur's magnitude barely changes** (ρ ≈ 0.53 after layer4, 0.47
  with everything random), so part of the IG-blur map reflects the image's own structure, not the model.
  Signed maps of all methods drop to ≈ 0. ![](figures/sanity/sanity_curves.png)

**Recommendation for the doctor.** Do not show one heatmap. A single map hides a choice (method, patch size, baseline)
that changes the answer, and no method is best on all checks: IG-blur is the most faithful but partly fails the sanity
check, while occlusion is the most plausible and passes the sanity check but is barely faithful. If a map is shown at all:
show **two independent methods side by side** (e.g. Occlusion-16 and IG-blur), with the settings, the faithfulness
score of that method and a clear "evidence, not proof" note. Treat disagreement between methods as a warning, not as noise.
Explanations tell *where the score is sensitive*, not *why the patient is sick* (no causality, no completeness).
The `/explain` endpoint follows this: it returns the method and settings, the in-lung share and a caveat with every map.

## 4. Q3: Attribution outside the lungs: what might the model be using?

![](figures/outside_lungs/outside_lungs_gallery.png)

We ranked the 200 images by the share of evidence outside the lung mask. In the worst cases (e.g. test #544, #95, #215,
#99) 70–94% of the evidence lies outside the lungs, on **ECG electrodes and wires, tubes/lines, the "R" side marker,
the shoulders/neck and the collimation border**. Across all images, about 19% of the evidence falls on the 10-px image border
and 12–15% in the corners.

**Counter-check (does the model really use it?)**: blur one region on all 624 test images and count flipped predictions:

| region blurred | area | AUC | flips | normal → pneumonia | pneumonia → normal |
|---|---|---|---|---|---|
| lungs | 29% | 0.972 | 6.7% | 7.0% | 6.6% |
| **everything outside the lungs** | 71% | 0.966 | **21.5%** | **54.9%** | 0% |
| border frame (10 px) | 29% | 0.991 | 2.6% | 6.1% | 0.3% |
| corners | 19% | 0.992 | 2.1% | 5.3% | 0% |
| bottom / abdomen | 11% | 0.993 | 2.6% | 6.6% | 0% |

![](figures/outside_lungs/region_ablation.png)

**Interpretation.** Blurring outside the lungs turns **more than half of the normal X-rays into "pneumonia"**, while
it never makes a pneumonia image look normal. The model's "normal" decision depends on sharp structure across the
whole image (ribs, clavicles, borders), not only on clear lung fields. Its "pneumonia" decision is partly
"the image lacks normal sharp texture". This is the same failure family as Zech et al. (2018): context that
correlates with the label. Likely cues: devices (sicker children carry more electrodes and lines), image
sharpness and exposure, patient positioning and markers. Border and corner blur alone change few predictions (≈ 2%),
so the text markers are not the main shortcut. The broad context and global texture are.
Because of this finding, the border/corner region test is now a **behavioural test** (`tests/test_behaviour.py`,
≤ 5% flips) that a future model must pass.
*Caveat:* the mask is fixed and conservative (two ellipses). Real lungs extend past it on some children, so part of
the "outside" attribution sits on the lung edges and the heart border.

## 5. MLOps view

| stage | what we did |
|---|---|
| reproducibility | uv lockfile, CPU torch wheels, seed 42, official split, config in `configs/config.yaml` |
| tracking | MLflow (Docker, sqlite + artifact store): params, metrics, ROC, confusion matrix, all explanation figures/tables **on the run of the version they explain** |
| registry and gate | `@champion` only after the gate; gate report stored as version tags + `gate/gate_report.json` |
| tests and CI | ruff; pytest: data contract, explainers on a toy model with known important pixels, deletion curve, API with a fake model, behaviour; GitHub Actions builds the image and smoke-tests `/health` |
| serving | FastAPI in Docker Compose (image tag = git SHA): `/predict`, `/explain` (method, patch size, baseline, `run_async` job for slow occlusion), demo page |
| governance | model card + datasheet logged with v3 |

Explanation cost (CPU, per image): Occlusion-32 0.4–0.6 s, IG 0.8–1.4 s, Occlusion-16 1.6–2.8 s (225 forward passes).
IG is served synchronously; Occlusion-16 can run as a background job.

## 6. Limitations
- The test split was used for the gate and for reporting (no separate held-out set). The 8 train/val duplicates make val AUC slightly optimistic.
- The PDF's short IG brief was not available; IG uses the defaults of Sundararajan et al. (2017) (50 steps, Captum default Gauss-Legendre).
- Faithfulness measured on 200 correctly classified images. 128 px, one hospital, children only.

**References.** Sundararajan et al. 2017 (IG); Zeiler & Fergus 2014 (Occlusion); Adebayo et al. 2018 (sanity checks);
Zech et al. 2018 (confounders in chest X-ray CNNs); Yang et al. 2023 (MedMNIST v2).
