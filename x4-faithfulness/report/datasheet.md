# Datasheet: PneumoniaMNIST (128 px) as used by X4

## Motivation and source
MedMNIST v2 version of the Kermany et al. 2018 paediatric chest X-ray dataset (Guangzhou Women and Children's
Medical Center, children aged 1–5). Loaded with `medmnist.PneumoniaMNIST(split=..., size=128)`; licence CC BY 4.0.

## Composition (official split, used unchanged)
| split | images | pneumonia share |
|---|---|---|
| train | 4,708 | 74.2% |
| val | 524 | ~74% |
| test | 624 | 62.5% |

- One grayscale frontal X-ray per image, resized to 128x128, labels 0 = normal, 1 = pneumonia (bacterial + viral merged).
- Class imbalance handled with `pos_weight` in the loss; metrics reported as AUC, sensitivity, specificity.

## Quality checks (data contract, `tests/test_data_contract.py`)
- Sizes, shapes, value range and label set are asserted.
- Exact-duplicate hashing: **0 images shared between train and test**, 8 train–val duplicates, 18 duplicates within train,
  3 within test, no duplicate with conflicting labels. The few train–val duplicates make validation AUC slightly optimistic;
  test AUC is unaffected.

## Known biases and artefacts
- Single hospital, single age group, single scanner population.
- Images contain burned-in markers ("R"/"L" letters, text), ECG electrodes, wires and tubes, and variable collimation
  borders. These can correlate with the label (sicker children carry more devices) and are a shortcut risk (see model card).
- Labels come from the original dataset graders; no radiologist re-review in this project.

## Preprocessing in this project
Pixels scaled to [0, 1]; normalisation happens inside the model. Training augmentation only (rotation ±10°, translate 5%,
scale ±7%, brightness/contrast ±20%, no horizontal flip because of anatomy). Seed 42.
