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

from src.data import (CLASSES, TEXT_SHARE, chest_sides, corner_text, images_for, list_images,
                      load_image, to_unit_square)

EMPTY_STD = 2.0  # an image whose pixels barely vary is nearly empty


def sharpness(img):
    """Variance of the Laplacian: low = blurry."""
    lap = (-4 * img[1:-1, 1:-1] + img[:-2, 1:-1] + img[2:, 1:-1]
           + img[1:-1, :-2] + img[1:-1, 2:])
    return float(lap.var())


def side_stats(img, name):
    """Numbers that give away the breast side: where the chest is, where the text is."""
    chest_left, chest_right = chest_sides(img)
    text_left, text_right = corner_text(img)
    return {f"chest_{name}": (chest_right - chest_left) / (chest_right + chest_left + 1e-6),
            f"text_left_{name}": text_left, f"text_right_{name}": text_right}


def image_stats(path):
    try:
        with Image.open(path) as im:
            fmt, mode, (w, h) = im.format, im.mode, im.size
        img = load_image(path)
    except Exception:  # corrupted file
        return {"corrupted": True}
    ready = to_unit_square(img)[0].numpy() * 255  # what the model really sees
    if ready.any():  # one real image is almost black: nothing is left once its text is hidden
        ready = ready[:, ready.any(axis=0)]  # without the black margins added at the sides
    return {**side_stats(img, "before"), **side_stats(ready, "after"),
            "corrupted": False, "format": fmt, "mode": mode, "width": w, "height": h,
            "mean": float(img.mean()), "std": float(img.std()), "sharpness": sharpness(img),
            "border_mean": float(np.concatenate([img[:5].ravel(), img[-5:].ravel(),
                                                 img[:, :5].ravel(), img[:, -5:].ravel()]).mean()),
            "md5": hashlib.md5(Path(path).read_bytes()).hexdigest()}


SIDE_FEATURES = ["chest", "text_left", "text_right"]


def side_only_f1(df, name):
    """Macro-F1 of a small model that only sees the side features. Folds are made by patient,
    so a patient is never both learned and predicted. Random guessing gives about 0.25."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    model = RandomForestClassifier(200, min_samples_leaf=20, class_weight="balanced",
                                   random_state=42, n_jobs=4)
    pred = cross_val_predict(model, df[[f"{c}_{name}" for c in SIDE_FEATURES]], df["folder_cls"],
                             groups=df["patient"], cv=GroupKFold(5))
    return f1_score(df["folder_cls"], pred, average="macro")


def shortcut_check(ok, selected):
    """Can the class be guessed from the breast side and the text, without the tissue?"""
    chest = np.where(ok["chest_before"] > 0, "chest right", "chest left")
    text = (ok[["text_left_before", "text_right_before"]] > TEXT_SHARE).set_axis(["l", "r"], axis=1)
    text = np.select([text["l"] & text["r"], text["l"], text["r"]],
                     ["text both", "text left", "text right"], "text none")
    print("chest side (brightness):\n" + pd.crosstab(ok["folder_cls"], chest).to_string())
    print("text side:\n" + pd.crosstab(ok["folder_cls"], text).to_string())
    print("chest x text:\n" + pd.crosstab(chest, text).to_string())
    for label, df in {"all images": ok, "selected images": ok[ok["path"].isin(selected)]}.items():
        print(f"side + text only, {label}: macro-F1 before {side_only_f1(df, 'before'):.3f}, "
              f"after {side_only_f1(df, 'after'):.3f}")
    print("after preprocessing: chest on the left in "
          f"{(ok['chest_after'] < 0).mean():.2%} of images (brightness), max text share "
          f"{ok[['text_left_after', 'text_right_after']].max().max():.3f}")


def report(df, selected):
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
    shortcut_check(ok, selected)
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
    """Grid of random images per class, as the model sees them (burned-in text hidden).
    Contains MRI: private folder only."""
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(CLASSES), per_class, figsize=(2 * per_class, 2.2 * len(CLASSES)))
    for i, cls in enumerate(CLASSES):
        sample = df[(df["folder_cls"] == cls) & ~df["corrupted"]].sample(per_class, random_state=42)
        for j, (_, row) in enumerate(sample.iterrows()):
            axes[i, j].imshow(to_unit_square(load_image(row["path"]))[0], cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_title(f"{cls} W{row['phase']}", fontsize=8)
            axes[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(out / "eda_examples.png", dpi=100)
    plt.close(fig)


def plot_masked_check(paths, out, name="masked_check.png"):
    """12 images exactly as the model sees them, to check side, text and hidden tissue by eye."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax, path in zip(axes.flat, paths):
        ax.imshow(to_unit_square(load_image(path))[0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(Path(path).stem.split("_")[0])  # class only
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / name, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    args = parser.parse_args()
    df = list_images(args.data)
    with ProcessPoolExecutor(4) as pool:  # 12494 images: 4 processes instead of one
        stats = list(pool.map(image_stats, df["path"], chunksize=100))
    df = pd.concat([df, pd.DataFrame(stats)], axis=1)
    selected = images_for(args.data)
    report(df, set(selected["path"]))
    plot_charts(df, Path("outputs/figures") / args.data)
    private = Path("outputs/private") / args.data
    plot_examples(df, private)
    plot_masked_check(selected.groupby("folder_cls").sample(3, random_state=42)["path"], private)


if __name__ == "__main__":
    main()
