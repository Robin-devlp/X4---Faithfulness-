"""Quality gate (course 7): the checks a candidate must pass before it receives an alias.

1. test AUC >= an absolute floor
2. if the alias already points to a model: beat it by more than `se_margin` standard errors of AUC
"""

import json
import math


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
