"""Train one experiment described by a YAML config.

python -m src.train --config configs/e2_resnet18_frozen.yaml --data fake
One line per epoch goes to outputs/logs/<data>/<name>.log, only the summary is printed.
"""
import argparse
import os
import random
from functools import partial
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.data import (CLASSES, CLIP_PERCENTILES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
                      TEXT_CORNER, TEXT_STRIP, MRIDataset, build_augment, images_for, work_dir)
from src.models import build_model, set_train_mode

DEFAULTS = {"images": "selected", "unfreeze": "none", "lr": 1e-3, "head_lr": 1e-3,
            "weight_decay": 0.0, "epochs": 30, "patience": 5, "batch_size": 32,
            "class_weights": False, "augment": "light", "dropout": 0.3, "num_workers": 2,
            "seed": 42}


def load_config(path):
    with open(path) as f:
        return {**DEFAULTS, **yaml.safe_load(f)}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def with_splits(df, data):
    """Add the split column (train/val/test) from splits.csv, by patient."""
    splits = pd.read_csv(work_dir(data) / "splits.csv")
    return df.assign(split=df["patient"].map(dict(zip(splits["patient"], splits["split"]))))


def get_frames(cfg, data):
    """Train on cfg['images'] (selected or all); always validate on the selected images,
    so every experiment is compared on exactly the same validation set."""
    train = with_splits(images_for(data, cfg["images"]), data)
    val = with_splits(images_for(data, "selected"), data)
    return train[train["split"] == "train"], val[val["split"] == "val"]


def make_loader(df, cfg, augment=None, shuffle=False):
    g = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(MRIDataset(df, augment), batch_size=cfg["batch_size"], shuffle=shuffle,
                      num_workers=cfg["num_workers"], generator=g,
                      persistent_workers=cfg["num_workers"] > 0,
                      worker_init_fn=partial(seed_worker, base=cfg["seed"]))


def seed_worker(worker_id, base):
    """Each loader worker gets its own fixed seed, so augmentation is reproducible."""
    np.random.seed(base + worker_id)
    random.seed(base + worker_id)


def class_weights(train_df):
    """n / (k * n_c): rare classes weigh more. Computed on the train set only."""
    counts = train_df["label"].value_counts().reindex(range(len(CLASSES)), fill_value=0)
    return torch.tensor(len(train_df) / (len(CLASSES) * counts.clip(lower=1).values),
                        dtype=torch.float32)


def make_optimizer(model, cfg):
    """AdamW. The new head may use a larger learning rate than pretrained layers,
    which should only move a little."""
    head = [p for n, p in model.named_parameters() if n.startswith("fc.") and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not n.startswith("fc.") and p.requires_grad]
    groups = [{"params": head, "lr": cfg["head_lr"]}]
    if rest:
        groups.append({"params": rest, "lr": cfg["lr"]})
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


@torch.no_grad()
def predict_probs(model, loader, device):
    """Softmax scores and true labels for a whole loader."""
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            probs.append(torch.softmax(model(x.to(device)).float(), 1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device):
    set_train_mode(model)
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        with torch.autocast(device.type, enabled=device.type == "cuda"):  # mixed precision
            logits = model(x)
            loss = loss_fn(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


def validate(model, loader, loss_fn, device):
    probs, labels = predict_probs(model, loader, device)
    loss = loss_fn(torch.log(torch.from_numpy(probs).clamp_min(1e-8)),
                   torch.from_numpy(labels).long()).item()
    preds = probs.argmax(1)
    return loss, float((preds == labels).mean()), float(f1_score(labels, preds, average="macro"))


def checkpoint(model, cfg, data, epoch, f1):
    return {"state_dict": model.state_dict(), "config": cfg, "data": data, "classes": CLASSES,
            "epoch": epoch, "val_macro_f1": f1,
            "preprocessing": {"image_size": IMAGE_SIZE, "clip_percentiles": CLIP_PERCENTILES,
                              "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "phases": "after W0",
                              "orient": "chest left", "text_strip": TEXT_STRIP,
                              "text_corner": TEXT_CORNER}}


def plot_curves(history, name, data):
    """Loss and accuracy curves (train vs validation), to read over/underfitting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.DataFrame(history, index=range(1, len(history) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    h[["train_loss", "val_loss"]].plot(ax=axes[0], title="loss", xlabel="epoch")
    h[["train_acc", "val_acc", "val_macro_f1"]].plot(ax=axes[1], title="accuracy / F1",
                                                     xlabel="epoch")
    path = Path("outputs/figures") / data / f"curves_{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def train(cfg, data):
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df, val_df = get_frames(cfg, data)
    train_loader = make_loader(train_df, cfg, build_augment(cfg["augment"]), shuffle=True)
    val_loader = make_loader(val_df, cfg)

    model = build_model(cfg).to(device)
    weights = class_weights(train_df).to(device) if cfg["class_weights"] else None
    train_loss_fn = nn.CrossEntropyLoss(weight=weights)
    val_loss_fn = nn.NLLLoss()  # unweighted, so val loss is comparable between runs
    optimizer = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    ckpt_path = Path("models") / data / f"{cfg['name']}.pt"
    log_path = Path("outputs/logs") / data / f"{cfg['name']}.log"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(f"acr_{data}")
    best_f1, best_acc, best_epoch, history = -1.0, 0.0, 0, []
    with mlflow.start_run(run_name=cfg["name"]), open(log_path, "w") as log:
        mlflow.log_params({**cfg, "n_train_images": len(train_df), "n_val_images": len(val_df),
                           "device": str(device), "preprocessing": "gray, chest left, "
                           "text masked, clip p1-p99, "
                           "pad to 224, 3ch, ImageNet norm"})
        for epoch in range(1, cfg["epochs"] + 1):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, train_loss_fn, optimizer,
                                              scaler, device)
            va_loss, va_acc, va_f1 = validate(model, val_loader, val_loss_fn, device)
            row = {"train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss,
                   "val_acc": va_acc, "val_macro_f1": va_f1}
            history.append(row)
            mlflow.log_metrics(row, step=epoch)
            log.write(f"epoch {epoch:3d} " + " ".join(f"{k} {v:.4f}" for k, v in row.items()) + "\n")
            log.flush()
            if va_f1 > best_f1:  # keep the best epoch on validation macro-F1
                best_f1, best_acc, best_epoch = va_f1, va_acc, epoch
                torch.save(checkpoint(model, cfg, data, epoch, va_f1), ckpt_path)
            elif epoch - best_epoch >= cfg["patience"]:
                break  # early stopping: no progress for `patience` epochs
        mlflow.log_metrics({"best_val_macro_f1": best_f1, "best_val_acc": best_acc,
                            "best_epoch": best_epoch})
        mlflow.log_artifact(str(log_path))
        mlflow.log_artifact(str(plot_curves(history, cfg["name"], data)))
    print(f"{cfg['name']} [{data}]: best val macro-F1 {best_f1:.3f} at epoch {best_epoch}/"
          f"{len(history)} | train {len(train_df)} img, val {len(val_df)} img -> {ckpt_path}")
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    args = parser.parse_args()
    train(load_config(args.config), args.data)


if __name__ == "__main__":
    main()
