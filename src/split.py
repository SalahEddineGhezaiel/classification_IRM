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
N_FOLDS = 5       # 60/20/20: with only 9 ACR5 patients, 7 folds leaves 1 per class in val/test
MIN_PATIENTS = 2  # per class, in validation and in test
MAX_SEEDS = 100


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
    """5 folds. Each class needs at least 2 patients in validation and in test, otherwise
    its F1 there rests on a single patient. If seed 42 does not give that, try 43, 44...
    and keep the first that works. Decided from patient counts only, before any training."""
    for seed in range(SEED, SEED + MAX_SEEDS):
        split_of = assign_splits(df, N_FOLDS, seed)
        counts = patients_per_class(df, split_of).reindex(index=["train", "val", "test"],
                                                         columns=CLASSES, fill_value=0)
        if counts.loc[["val", "test"]].min().min() >= MIN_PATIENTS:
            return split_of, seed, counts
    raise SystemExit(f"no seed in {SEED}..{SEED + MAX_SEEDS - 1} gives {MIN_PATIENTS} patients "
                     "per class in validation and test")


def summary(df, split_of):
    """Images and patients per class in each split (numbers only, no IDs)."""
    df = df.assign(split=df["patient"].map(split_of))
    images = df.groupby(["split", "folder_cls"]).size().unstack(fill_value=0)
    patients = df.groupby(["split", "folder_cls"])["patient"].nunique().unstack(fill_value=0)
    return images, patients


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    parser.add_argument("--preview", action="store_true",
                        help="use all slices and write nothing (before the review is done)")
    args = parser.parse_args()
    df = images_for(args.data, "all" if args.preview else "selected")
    split_of, seed, _ = make_split(df)
    out = "preview, nothing written"
    if not args.preview:
        out = work_dir(args.data) / "splits.csv"
        pd.DataFrame(sorted(split_of.items()), columns=["patient", "split"]).to_csv(out, index=False)
    images, patients = summary(df, split_of)
    print(f"{N_FOLDS} folds, seed {seed} -> {out}\nimages:\n{images}\npatients:\n{patients}")


if __name__ == "__main__":
    main()
