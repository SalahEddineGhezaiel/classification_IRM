"""Patient-level split into train / validation / test.

All images of a patient go to the same split, otherwise the model would be tested
on a patient it has already seen. A patient number seen in several classes is one
patient (one breast per class), so the split is done per patient number.

python -m src.split --data fake
"""
import argparse

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data import CLASSES, images_for, work_dir

SEED = 42
MIN_PATIENTS = 4  # per class, in validation and in test


def assign_splits(df, n_folds, seed=SEED):
    """One fold = test, the next = validation, the rest = train.
    StratifiedGroupKFold keeps patients whole (groups) and class proportions close (y)."""
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    split_of = {}
    for fold, (_, idx) in enumerate(folds.split(df, df["label"], groups=df["patient"])):
        name = "test" if fold == 0 else "val" if fold == 1 else "train"
        for patient in df["patient"].iloc[idx].unique():
            split_of[patient] = name
    return split_of


def patients_per_class(df, split_of):
    df = df.assign(split=df["patient"].map(split_of))
    return df.groupby(["split", "folder_cls"])["patient"].nunique().unstack(fill_value=0)


def make_split(df):
    """Try 7 folds (about 70/15/15). If a class has fewer than 4 patients in validation
    or test, metrics on that class would be too noisy: fall back to 5 folds (60/20/20)."""
    for n_folds in (7, 5):
        split_of = assign_splits(df, n_folds)
        counts = patients_per_class(df, split_of).reindex(columns=CLASSES, fill_value=0)
        if counts.loc[["val", "test"]].min().min() >= MIN_PATIENTS:
            break
    return split_of, n_folds, counts


def summary(df, split_of):
    """Images and patients per class in each split (numbers only, no IDs)."""
    df = df.assign(split=df["patient"].map(split_of))
    images = df.groupby(["split", "folder_cls"]).size().unstack(fill_value=0)
    patients = df.groupby(["split", "folder_cls"])["patient"].nunique().unstack(fill_value=0)
    return images, patients


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    args = parser.parse_args()
    df = images_for(args.data, "selected")
    split_of, n_folds, _ = make_split(df)
    out = work_dir(args.data) / "splits.csv"
    pd.DataFrame(sorted(split_of.items()), columns=["patient", "split"]).to_csv(out, index=False)
    images, patients = summary(df, split_of)
    print(f"{n_folds} folds -> {out}\nimages:\n{images}\npatients:\n{patients}")


if __name__ == "__main__":
    main()
