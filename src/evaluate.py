"""Evaluate trained models. Validation by default; the test set needs --final.

python -m src.evaluate --data fake --names e1_cnn_scratch e2_resnet18_frozen
python -m src.evaluate --data real --names e3a_finetune --final     (once, at the very end)
python -m src.evaluate --data fake --compare                        (comparison table)
python -m src.evaluate --data real --export                         (MLflow -> docs/experiments.csv)
python -m src.evaluate --data real --baselines                      (chance level, no model is run)
python -m src.evaluate --data real --names e2_resnet18_frozen --note "head learns slowly..."
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from src.data import CLASSES, images_for
from src.models import build_model
from src.train import make_loader, predict_probs, with_splits

RESULTS = Path("outputs/results")


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"], pretrained=False)  # weights come from the checkpoint
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def metrics(labels, preds):
    p, r, f, n = precision_recall_fscore_support(labels, preds, labels=range(len(CLASSES)),
                                                 zero_division=0)
    return {"accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", labels=range(len(CLASSES)),
                                 zero_division=0),
            "weighted_f1": f1_score(labels, preds, average="weighted",
                                    labels=range(len(CLASSES)), zero_division=0),
            "per_class": {c: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(n[i])}
                          for i, c in enumerate(CLASSES)},
            "confusion": confusion_matrix(labels, preds, labels=range(len(CLASSES))).tolist()}


def majority_baseline(train_labels, labels):
    """Score of always predicting the largest train class: any model must beat it."""
    majority = np.bincount(train_labels, minlength=len(CLASSES)).argmax()
    preds = np.full_like(labels, majority)
    return {"class": CLASSES[majority], "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", labels=range(len(CLASSES)),
                                 zero_division=0)}


def per_case(df, probs):
    """Average the scores of all images of a case (class + patient), then predict.
    Closer to how a radiologist decides: one answer per breast, not per image."""
    scores = pd.DataFrame(probs, index=df.index).groupby(df["case_id"]).mean()
    labels = df.groupby("case_id")["label"].first().loc[scores.index].values
    return {"n_cases": len(scores), **metrics(labels, scores.values.argmax(1))}


def save_confusion(cm, name, data, split):
    path = Path("outputs/figures") / data / f"cm_{name}_{split}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay(np.array(cm), display_labels=CLASSES).plot(ax=ax, colorbar=False)
    ax.set_title(f"{name} ({split})")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def evaluate(name, data, split):
    out = RESULTS / data / f"{name}_{split}.json"
    if split == "test" and data == "real" and out.exists():
        raise SystemExit(f"{out} exists: the test set is used only once.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(Path("models") / data / f"{name}.pt", device)
    df = with_splits(images_for(data, "selected"), data)
    part = df[df["split"] == split].reset_index(drop=True)
    probs, labels = predict_probs(model, make_loader(part, ckpt["config"]), device)
    preds = probs.argmax(1)
    result = {"name": name, "data": data, "split": split, "n_images": len(part),
              "n_patients": int(part["patient"].nunique()), "epoch": ckpt["epoch"],
              **metrics(labels, preds),
              "baseline": majority_baseline(df.loc[df["split"] == "train", "label"].values,
                                            labels),
              "case": per_case(part, probs)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float))
    save_confusion(result["confusion"], name, data, split)
    print(f"{name} [{data} {split}] images {len(part)}, patients {result['n_patients']} | "
          f"acc {result['accuracy']:.3f} macro-F1 {result['macro_f1']:.3f} "
          f"weighted-F1 {result['weighted_f1']:.3f} | per case macro-F1 "
          f"{result['case']['macro_f1']:.3f} ({result['case']['n_cases']} cases) | "
          f"baseline macro-F1 {result['baseline']['macro_f1']:.3f}")
    return result


def compare(data):
    """Validation and test side by side, one row per experiment."""
    rows = {}
    for path in sorted((RESULTS / data).glob("*.json")):
        r = json.loads(path.read_text())
        row = rows.setdefault(r["name"], {"experiment": r["name"]})
        row[f"{r['split']}_acc"] = round(r["accuracy"], 3)
        row[f"{r['split']}_macro_f1"] = round(r["macro_f1"], 3)
        row[f"{r['split']}_weighted_f1"] = round(r["weighted_f1"], 3)
        row[f"{r['split']}_case_macro_f1"] = round(r["case"]["macro_f1"], 3)
    table = pd.DataFrame(list(rows.values()))
    cols = [f"{s}_{m}" for s in ("val", "test") for m in ("acc", "macro_f1", "weighted_f1",
                                                     "case_macro_f1")]
    table = table.reindex(columns=["experiment"] + cols)
    table.insert(1, "data", data.upper())  # FAKE results must never reach the report
    table.to_csv(RESULTS / data / "comparison.csv", index=False)
    print(table.to_string(index=False))


def chance_level(support, draws=10000):
    """Mean scores of guessing each of the 4 classes with probability 1/4, simulated many times.
    `low` and `high` hold 95% of the macro-F1 values. Each guess is independent."""
    rng = np.random.default_rng(42)
    k, support = len(CLASSES), np.array(support)
    # one confusion matrix per draw: rows = true class, columns = guessed class
    cm = np.stack([rng.multinomial(n, [1 / k] * k, size=draws) for n in support], axis=1)
    hits = cm[:, range(k), range(k)]
    f1 = 2 * hits / (support + cm.sum(1))  # same as 2PR / (P + R)
    macro = f1.mean(1)
    low, high = np.percentile(macro, [2.5, 97.5])
    return {"accuracy": (hits.sum(1) / support.sum()).mean(), "macro_f1": macro.mean(),
            "weighted_f1": (f1 * support).sum(1).mean() / support.sum(), "low": low, "high": high}


def save_baselines(data, name="e2_resnet18_frozen"):
    """Chance level per image and per case, from the class counts already saved in the result
    files (the same for every experiment). No model and no image is used."""
    out = {}
    for split in ("val", "test"):
        saved = json.loads((RESULTS / data / f"{name}_{split}.json").read_text())
        for unit, result in (("images", saved), ("cases", saved["case"])):
            support = [result["per_class"][c]["support"] for c in CLASSES]
            out[f"{split}_{unit}"] = {"support": support, **chance_level(support)}
    folder = RESULTS / data / "baselines"  # a subfolder, so compare() does not read it
    folder.mkdir(exist_ok=True)
    (folder / "chance.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, default=lambda v: round(float(v), 3)))


def export_runs():
    """Real MLflow runs -> docs/experiments.csv (parameters, best metric, observation)."""
    import mlflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    runs = mlflow.search_runs(experiment_names=["acr_real"])
    keep = [c for c in runs.columns if c.startswith(("params.", "tags.observation"))
            or c in ("run_id", "start_time", "metrics.best_val_macro_f1", "metrics.best_val_acc",
                     "metrics.best_epoch")]
    runs[keep].to_csv("docs/experiments.csv", index=False)
    print(f"{len(runs)} real runs -> docs/experiments.csv")


def add_observation(name, data, text):
    """Write the observation on the latest MLflow run of this experiment, after looking
    at its results (curves, confusion matrix)."""
    import mlflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    runs = mlflow.search_runs(experiment_names=[f"acr_{data}"],
                              filter_string=f"tags.mlflow.runName = '{name}'",
                              order_by=["start_time DESC"], max_results=1)
    if runs.empty:
        raise SystemExit(f"no run named {name}")
    mlflow.MlflowClient().set_tag(runs["run_id"].iloc[0], "observation", text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    parser.add_argument("--names", nargs="*", default=[])
    parser.add_argument("--final", action="store_true", help="evaluate on the test set")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--note", help="observation for the run named in --names")
    args = parser.parse_args()
    if args.note:
        for name in args.names:
            add_observation(name, args.data, args.note)
        return
    for name in args.names:
        evaluate(name, args.data, "test" if args.final else "val")
    if args.compare:
        compare(args.data)
    if args.baselines:
        save_baselines(args.data)
    if args.export:
        if args.data != "real":
            raise SystemExit("Only real runs are exported.")
        export_runs()


if __name__ == "__main__":
    main()
