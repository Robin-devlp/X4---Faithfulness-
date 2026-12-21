"""Train a pneumonia classifier, evaluate it on the test set, register it in MLflow and run the quality gate.

    uv run python -m x4.train --arch resnet18     # main model  -> alias @champion if the gate passes
    uv run python -m x4.train --arch small_cnn    # secondary   -> alias @baseline if the gate passes
    uv run python -m x4.train --arch small_cnn --smoke   # 1 short epoch on a few images, nothing registered
"""

import argparse
import copy
import json
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, Subset

from x4 import gate, mlflow_utils
from x4.config import load_config
from x4.data import load_split, make_loaders, set_seed
from x4.model import build_model, predict_proba


def evaluate(model, x: torch.Tensor, y: torch.Tensor) -> tuple[dict, np.ndarray]:
    p = predict_proba(model, x).numpy()
    y_np = y.numpy().astype(int)
    pred = (p > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_np, pred, labels=[0, 1]).ravel()
    metrics = {
        "auc": float(roc_auc_score(y_np, p)),
        "accuracy": float((pred == y_np).mean()),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
    }
    return metrics, p


def save_figures(out: Path, y_test: np.ndarray, p_test: np.ndarray, history: list[dict], title: str) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    RocCurveDisplay.from_predictions(y_test, p_test, ax=ax, name=title)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_title("ROC on the test set")
    fig.tight_layout()
    fig.savefig(out / "roc_test.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (p_test > 0.5).astype(int), display_labels=["normal", "pneumonia"], ax=ax, colorbar=False
    )
    ax.set_title("Test set, threshold 0.5")
    fig.tight_layout()
    fig.savefig(out / "confusion_test.png", dpi=150)
    plt.close(fig)

    ep = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(6, 3.5))
    ax1.plot(ep, [h["train_loss"] for h in history], "o-", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h["val_auc"] for h in history], "s-", color="tab:orange", label="val AUC")
    ax2.set_ylabel("val AUC")
    fig.legend(loc="lower center", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["resnet18", "small_cnn"], required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 128 images, no MLflow")
    args = ap.parse_args()

    cfg = load_config()
    hp = dict(cfg["train"][args.arch])
    if args.epochs:
        hp["epochs"] = args.epochs
    set_seed(cfg["seed"])

    loaders = make_loaders(cfg, hp["batch_size"])
    x_val, y_val = load_split("val", cfg["data_dir"], cfg["img_size"])
    x_test, y_test = load_split("test", cfg["data_dir"], cfg["img_size"])
    if args.smoke:
        hp["epochs"] = 1
        loaders["train"] = DataLoader(Subset(loaders["train"].dataset, range(128)), batch_size=32)
        x_val, y_val, x_test, y_test = x_val[:64], y_val[:64], x_test[:64], y_test[:64]

    y_train = loaders["train"].dataset.y if not args.smoke else loaders["train"].dataset.dataset.y[:128]
    n_pos = float(y_train.sum())
    pos_weight = torch.tensor((len(y_train) - n_pos) / n_pos)

    model = build_model(args.arch)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["epochs"])
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history, best_auc, best_state = [], -1.0, None
    t_start = time.time()
    for epoch in range(1, hp["epochs"] + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for xb, yb in loaders["train"]:
            opt.zero_grad()
            loss = loss_fn(model(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        sched.step()
        val_auc = roc_auc_score(y_val.numpy(), predict_proba(model, x_val).numpy())
        history.append({"epoch": epoch, "train_loss": total / n, "val_auc": float(val_auc)})
        print(f"[{args.arch}] epoch {epoch}/{hp['epochs']}  loss={total / n:.4f}  val_auc={val_auc:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if val_auc > best_auc:
            best_auc, best_state = val_auc, copy.deepcopy(model.state_dict())
    train_seconds = time.time() - t_start

    model.load_state_dict(best_state)
    model.eval()
    test_metrics, p_test = evaluate(model, x_test, y_test)
    print(f"[{args.arch}] best val_auc={best_auc:.4f}  TEST: " + "  ".join(f"{k}={v:.4f}" for k, v in test_metrics.items()))

    if args.smoke:
        print("smoke run OK (nothing logged)")
        return

    client = mlflow_utils.setup(cfg)
    current = mlflow_utils.version_by_alias(client, cfg["model_name"], hp["alias"])
    current_auc = client.get_run(current.run_id).data.metrics.get("test_auc") if current else None

    with mlflow.start_run(run_name=f"{args.arch}-train") as run:
        mlflow.set_tags({"arch": args.arch, "git_commit": mlflow_utils.git_commit(), "stage": "train"})
        mlflow.log_params({
            "arch": args.arch, "seed": cfg["seed"], "img_size": cfg["img_size"], **hp,
            "pos_weight": round(float(pos_weight), 4), "split": "official MedMNIST train/val/test",
            "n_train": len(y_train), "n_val": len(y_val), "n_test": len(y_test),
            "data_md5": mlflow_utils.dataset_md5(cfg),
            **{f"aug_{k}": v for k, v in cfg["augment"].items()},
        })
        for h in history:
            mlflow.log_metrics({"train_loss": h["train_loss"], "val_auc": h["val_auc"]}, step=h["epoch"])
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metrics({"best_val_auc": best_auc, "train_seconds": train_seconds})

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            save_figures(out, y_test.numpy().astype(int), p_test, history, args.arch)
            (out / "history.json").write_text(json.dumps(history, indent=2))
            mlflow.log_artifacts(tmp, "evaluation")

        mlflow.pytorch.log_model(model, "model", input_example=x_test[:1].numpy())

    mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", cfg["model_name"])
    client.set_model_version_tag(cfg["model_name"], mv.version, "arch", args.arch)

    report = gate.run_gate(y_test, test_metrics["auc"], current_auc, cfg["gate"])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gate_report.json"
        path.write_text(gate.report_json(report))
        client.log_artifact(run.info.run_id, str(path), "gate")
    client.set_model_version_tag(cfg["model_name"], mv.version, "gate_passed", str(report["passed"]))
    client.set_model_version_tag(cfg["model_name"], mv.version, "gate_checks", json.dumps(report["checks"]))

    print(f"[{args.arch}] registered {cfg['model_name']} v{mv.version}; gate: {json.dumps(report['checks'])}")
    if report["passed"]:
        client.set_registered_model_alias(cfg["model_name"], hp["alias"], str(mv.version))
        print(f"[{args.arch}] alias @{hp['alias']} -> v{mv.version}")
    else:
        print(f"[{args.arch}] gate FAILED: alias @{hp['alias']} unchanged")


if __name__ == "__main__":
    main()
