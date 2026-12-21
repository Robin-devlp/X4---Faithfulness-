"""Model card (course 10): rendered from the registry and the experiment summaries,
then logged as artifacts of the model version they describe (governance/)."""

import argparse
import json
from datetime import date

from x4 import mlflow_utils
from x4.config import ROOT, load_config

FIG = ROOT / "report" / "figures"


def _load(rel: str) -> dict:
    p = FIG / rel
    return json.loads(p.read_text()) if p.exists() else {}


def model_card(cfg: dict, mv, run) -> str:
    m, p, t = run.data.metrics, run.data.params, run.data.tags
    faith = _load("faithfulness/faithfulness_summary.json")
    secs = faith.get("seconds_per_image", {})
    region = _load("outside_lungs/outside_lungs_summary.json").get("region_ablation", {})
    out_flip = region.get("outside_lungs", {}).get("flip_rate_normal_to_pneumonia", float("nan"))
    border_flip = region.get("border_frame", {}).get("flip_rate", float("nan"))
    return f"""# Model card: {cfg['model_name']} v{mv.version} (@champion)

| | |
|---|---|
| Owner | X4 team, ESIB MLOps Fall 2026 |
| Version / alias | v{mv.version}, aliases: {', '.join(mv.aliases) or '-'} |
| Run id / git commit | `{mv.run_id}` / `{t.get('git_commit', 'unknown')}` |
| Architecture | {t.get('arch', 'resnet18')} (ImageNet-pretrained, fully fine-tuned on CPU), 1 output logit |
| Training | {p.get('epochs', '?')} epochs, AdamW lr {p.get('lr', '?')}, batch {p.get('batch_size', '?')}, seed {cfg['seed']}, BCE with pos_weight, augmentation (affine + brightness/contrast) |
| Training data | PneumoniaMNIST 128 px, official split, file md5 `{p.get('data_md5', 'not logged')}` |
| Quality gate | passed = {mv.tags.get('gate_passed', '?')}; checks: {mv.tags.get('gate_checks', '')} (evaluated {mv.tags.get('gate_evaluated', 'at training')}) |
| Card generated | {date.today().isoformat()} |

## Intended use
Teaching / research model to study **explanation faithfulness** on chest X-rays.
Decision support at most: it is **not a medical device** and must not be used to diagnose patients.
Input: one frontal chest X-ray, grayscale, 128x128, pixel values in [0, 1]. Output: p(pneumonia).

## Performance (official PneumoniaMNIST test split, 624 images)
| metric | value |
|---|---|
| AUC | {m.get('test_auc', float('nan')):.4f} |
| accuracy | {m.get('test_accuracy', m.get('test_acc', float('nan'))):.3f} |
| sensitivity | {m.get('test_sensitivity', float('nan')):.3f} |
| specificity | {m.get('test_specificity', float('nan')):.3f} |

At the 0.5 threshold the model misses about 5% of pneumonia cases (19 of 390) and raises 9 false alarms out of
234 normal X-rays. A screening use would favour a lower threshold (fewer missed cases, more false alarms).

## Explanations shipped with this version
`/explain` returns Occlusion (16 or 32 px patch) or Integrated Gradients (black or blurred baseline) of the pneumonia logit.
Mean CPU time per image: occlusion-16 {secs.get('occ16', 0):.1f} s, occlusion-32 {secs.get('occ32', 0):.1f} s,
IG {secs.get('ig_blur', 0):.1f} s. Faithfulness (deletion curves), plausibility (lung mask), sensitivity and the
randomisation sanity check are logged under `explanations/` of this run.

## Known limitations and risks
- **Featureless images are classified as pneumonia** (black, white, grey, blurred, noise: p > 0.99). The model learned
  "lack of normal lung texture" = pneumonia, so out-of-distribution inputs give confident wrong answers.
- **It uses context outside the lungs**: blurring everything outside a fixed lung mask flips
  {out_flip:.0%} of normal test images to pneumonia. Attribution often lands on ECG electrodes, wires, tubes and
  "R" side markers (Zech et al. 2018 style shortcuts). Border blur alone flips {border_flip:.1%}.
- **Explanations disagree**: occlusion and IG maps are almost uncorrelated (Spearman < 0.1); IG depends strongly on its
  baseline. Never show a single heatmap as "where the model looks"; IG with a blurred baseline partly fails the
  model-randomisation sanity check.
- 128 px images from one paediatric source (Guangzhou); not validated on adults, other hospitals or lateral views.
- The test split was used both for the gate and for reporting (no separate held-out set).

## Ethical considerations
- A false negative delays treatment of a sick child; a false positive leads to unnecessary tests or antibiotics.
- **Automation bias**: a confident heatmap can make a clinician trust the model more than it deserves. Maps must be
  labelled as "regions the score reacts to", never as "where the disease is", and a human makes every decision.
- The data come from one hospital and one age group; performance on other populations is unknown and may be worse.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="champion")
    args = ap.parse_args()
    cfg = load_config()
    client = mlflow_utils.setup(cfg)
    mv = client.get_model_version_by_alias(cfg["model_name"], args.alias)
    run = client.get_run(mv.run_id)
    out = ROOT / "report"
    for name, text in [("model_card.md", model_card(cfg, mv, run))]:
        path = out / name
        path.write_text(text, encoding="utf-8")
        mlflow_utils.log_to_version(client, mv, str(path), "governance")
        print("logged", name, "-> run", mv.run_id)
    client.set_model_version_tag(cfg["model_name"], mv.version, "model_card", "governance/model_card.md")


if __name__ == "__main__":
    main()
