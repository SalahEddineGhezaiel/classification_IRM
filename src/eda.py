"""Exploratory analysis: counts, sizes, intensities, quality, duplicates.

python -m src.eda --data fake
Charts without images -> outputs/figures/<data>/ ; the example grid (real MRI) ->
outputs/private/<data>/ (git-ignored, never opened by Claude on real data).
Prints numbers only, never filenames.
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data import CLASSES, list_images, load_image

EMPTY_STD = 2.0  # an image whose pixels barely vary is nearly empty


def sharpness(img):
    """Variance of the Laplacian: low = blurry."""
    lap = (-4 * img[1:-1, 1:-1] + img[:-2, 1:-1] + img[2:, 1:-1]
           + img[1:-1, :-2] + img[1:-1, 2:])
    return float(lap.var())


def image_stats(path):
    try:
        with Image.open(path) as im:
            fmt, mode, (w, h) = im.format, im.mode, im.size
        img = load_image(path)
    except Exception:  # corrupted file
        return {"corrupted": True}
    return {"corrupted": False, "format": fmt, "mode": mode, "width": w, "height": h,
            "mean": float(img.mean()), "std": float(img.std()), "sharpness": sharpness(img),
            "border_mean": float(np.concatenate([img[:5].ravel(), img[-5:].ravel(),
                                                 img[:, :5].ravel(), img[:, -5:].ravel()]).mean()),
            "md5": hashlib.md5(Path(path).read_bytes()).hexdigest()}


def shortcut_check(ok):
    """Can the class be guessed from global numbers alone, without looking at the tissue?
    Folds are made by patient, so a patient is never both learned and predicted.
    Macro-F1 near 0.25 (random guessing, 4 classes) = no obvious shortcut."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    for name, cols in {"size only": ["width", "height"],
                       "size + brightness + borders + sharpness":
                       ["width", "height", "mean", "std", "border_mean", "sharpness"]}.items():
        model = RandomForestClassifier(200, min_samples_leaf=20, class_weight="balanced",
                                       random_state=42, n_jobs=4)
        pred = cross_val_predict(model, ok[cols], ok["folder_cls"], groups=ok["patient"],
                                 cv=GroupKFold(5))
        print(f"shortcut check, {name}: macro-F1 {f1_score(ok['folder_cls'], pred, average='macro'):.3f}")
    print("width x class (images):\n" + pd.crosstab(ok["folder_cls"], ok["width"]).to_string())


def report(df):
    by_cls = df.groupby("folder_cls")
    print("images per class:", by_cls.size().to_dict())
    print("patients per class:", by_cls["patient"].nunique().to_dict())
    per_patient = df.groupby("case_id").size()
    print(f"images per case: min {per_patient.min()} median {per_patient.median():.0f} "
          f"max {per_patient.max()}")
    print("formats:", df["format"].value_counts().to_dict(), "| modes:",
          df["mode"].value_counts().to_dict())
    print("corrupted:", int(df["corrupted"].sum()))
    ok = df[~df["corrupted"]]
    # Shortcut check: if size/brightness/borders differ clearly by class, a model could
    # learn them instead of the tissue.
    print("per class (median):\n" + ok.groupby("folder_cls")[
        ["width", "height", "mean", "std", "border_mean", "sharpness"]].median().round(1).to_string())
    shortcut_check(ok)
    print("nearly empty (std <", EMPTY_STD, "):", int((ok["std"] < EMPTY_STD).sum()))
    blur_limit = ok["sharpness"].quantile(0.01)
    print(f"blurriest 1% threshold (Laplacian var): {blur_limit:.1f}, by class:",
          ok[ok["sharpness"] <= blur_limit].groupby("folder_cls").size().to_dict())
    dup = ok[ok.duplicated("md5", keep=False)]
    groups = dup.groupby("md5")
    print(f"exact duplicates: {len(dup)} files in {groups.ngroups} groups | groups spanning "
          f"several classes: {int((groups['folder_cls'].nunique() > 1).sum())}, several "
          f"patients: {int((groups['patient'].nunique() > 1).sum())}")


def plot_charts(df, out):
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    df.groupby("folder_cls").size().reindex(CLASSES).plot.bar(ax=axes[0], title="images per class")
    df.groupby("folder_cls")["patient"].nunique().reindex(CLASSES).plot.bar(
        ax=axes[1], title="patients per class")
    df.groupby("case_id").size().plot.hist(ax=axes[2], bins=20, title="images per case")
    fig.tight_layout()
    fig.savefig(out / "eda_counts.png", dpi=100)
    plt.close(fig)

    ok = df[~df["corrupted"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ok.boxplot("mean", by="folder_cls", ax=axes[0])
    axes[0].set_title("mean intensity per class")
    ok.boxplot("mean", by="phase", ax=axes[1])
    axes[1].set_title("mean intensity per phase")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(out / "eda_intensity.png", dpi=100)
    plt.close(fig)


def plot_examples(df, out, per_class=6):
    """Grid of random images per class. Contains MRI: private folder only."""
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(CLASSES), per_class, figsize=(2 * per_class, 2.2 * len(CLASSES)))
    for i, cls in enumerate(CLASSES):
        sample = df[(df["folder_cls"] == cls) & ~df["corrupted"]].sample(per_class, random_state=42)
        for j, (_, row) in enumerate(sample.iterrows()):
            axes[i, j].imshow(load_image(row["path"]), cmap="gray")
            axes[i, j].set_title(f"{cls} W{row['phase']}", fontsize=8)
            axes[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(out / "eda_examples.png", dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    args = parser.parse_args()
    df = list_images(args.data)
    with ProcessPoolExecutor(4) as pool:  # 12494 images: 4 processes instead of one
        stats = list(pool.map(image_stats, df["path"], chunksize=100))
    df = pd.concat([df, pd.DataFrame(stats)], axis=1)
    report(df)
    plot_charts(df, Path("outputs/figures") / args.data)
    plot_examples(df, Path("outputs/private") / args.data)


if __name__ == "__main__":
    main()
