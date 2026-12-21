# Model card: pneumonia-classifier v3 (@champion)

| | |
|---|---|
| Owner | X4 team, ESIB MLOps Fall 2026 |
| Version / alias | v3, aliases: champion |
| Run id / git commit | `da3cdcdfb86c49d8bc0e59b1a82887aa` / `aeb05b7` |
| Architecture | resnet18 (ImageNet-pretrained, fully fine-tuned on CPU), 1 output logit |
| Training | 6 epochs, AdamW lr 0.0003, batch 64, seed 42, BCE with pos_weight, augmentation (affine + brightness/contrast) |
| Quality gate | passed = True; checks: {"auc_floor": true, "beats_current": true, "invariance": true} |
| Card generated | 2026-12-21 |

## Intended use
Teaching / research model to study **explanation faithfulness** on chest X-rays.
Decision support at most: it is **not a medical device** and must not be used to diagnose patients.
Input: one frontal chest X-ray, grayscale, 128x128, pixel values in [0, 1]. Output: p(pneumonia).

## Performance (official PneumoniaMNIST test split, 624 images)
| metric | value |
|---|---|
| AUC | 0.9934 |
| accuracy | 0.955 |
| sensitivity | 0.951 |
| specificity | 0.962 |

## Explanations shipped with this version
`/explain` returns Occlusion (16 or 32 px patch) or Integrated Gradients (black or blurred baseline) of the pneumonia logit.
Mean CPU time per image: occlusion-16 2.8 s, occlusion-32 0.6 s,
IG 1.4 s. Faithfulness (deletion curves), plausibility (lung mask), sensitivity and the
randomisation sanity check are logged under `explanations/` of this run.

## Known limitations and risks
- **Featureless images are classified as pneumonia** (black, white, grey, blurred, noise: p > 0.99). The model learned
  "lack of normal lung texture" = pneumonia, so out-of-distribution inputs give confident wrong answers.
- **It uses context outside the lungs**: blurring everything outside a fixed lung mask flips
  55% of normal test images to pneumonia. Attribution often lands on ECG electrodes, wires, tubes and
  "R" side markers (Zech et al. 2018 style shortcuts). Border blur alone flips 2.6%.
- **Explanations disagree**: occlusion and IG maps are almost uncorrelated (Spearman < 0.1); IG depends strongly on its
  baseline. Never show a single heatmap as "where the model looks"; IG with a blurred baseline partly fails the
  model-randomisation sanity check.
- 128 px images from one paediatric source (Guangzhou); not validated on adults, other hospitals or lateral views.
- The test split was used both for the gate and for reporting (no separate held-out set).
