"""Quality gate (course 7): the checks a candidate must pass before it receives an alias.

1. test AUC >= an absolute floor
2. if the alias already points to a model: beat it by more than `se_margin` standard errors of AUC

Re-evaluate an existing version with the current rules (updates its tags and gate/gate_report.json):
    uv run python -m x4.gate --version 3 --alias champion
"""

import argparse
import json
import math
import tempfile
from datetime import date
from pathlib import Path


def auc_standard_error(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982) standard error of an AUC."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return math.sqrt(max(var, 0.0))


def run_gate(y_test, test_auc: float, champion_auc: float | None, cfg_gate: dict) -> dict:
    n_pos = int(y_test.sum())
    n_neg = len(y_test) - n_pos
    se = auc_standard_error(test_auc, n_pos, n_neg)
    checks = {
        "auc_floor": test_auc >= cfg_gate["min_test_auc"],
        "beats_current": True if champion_auc is None else test_auc > champion_auc + cfg_gate["se_margin"] * se,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "test_auc": test_auc,
        "auc_se": se,
        "current_alias_auc": champion_auc,
    }


def report_json(report: dict) -> str:
    return json.dumps(report, indent=2)


def main() -> None:
    from x4 import mlflow_utils
    from x4.config import load_config
    from x4.data import load_split

    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--alias", default="champion")
    args = ap.parse_args()
    cfg = load_config()
    client = mlflow_utils.setup(cfg)
    name = cfg["model_name"]
    mv = client.get_model_version(name, args.version)
    run = client.get_run(mv.run_id)
    _, y_test = load_split("test", cfg["data_dir"], cfg["img_size"])
    holder = mlflow_utils.version_by_alias(client, name, args.alias)
    champion_auc = None
    if holder is not None and holder.version != mv.version:
        champion_auc = client.get_run(holder.run_id).data.metrics["test_auc"]
    report = run_gate(y_test, run.data.metrics["test_auc"], champion_auc, cfg["gate"])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gate_report.json"
        path.write_text(report_json(report))
        client.log_artifact(mv.run_id, str(path), "gate")
    client.set_model_version_tag(name, mv.version, "gate_passed", str(report["passed"]))
    client.set_model_version_tag(name, mv.version, "gate_checks", json.dumps(report["checks"]))
    client.set_model_version_tag(name, mv.version, "gate_evaluated", date.today().isoformat())
    if "data_md5" not in run.data.params:
        client.log_param(mv.run_id, "data_md5", mlflow_utils.dataset_md5(cfg))
    print(report_json(report))


if __name__ == "__main__":
    main()
