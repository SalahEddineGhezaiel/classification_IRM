"""Patient-level split into train / validation / test.

All images of a patient go to the same split, otherwise the model would be tested
on a patient it has already seen. A patient number seen in several classes is one
patient (one breast per class), so the split is done per patient number.

The split depends only on the patients and their classes, not on which slices the
review keeps (every case keeps at least 3 slices). So it is drawn once, before the
review, and frozen:

python -m src.split --data real --freeze   (once: draws data/patient_split.csv)
python -m src.split --data real            (after the review: writes data/splits.csv
                                             from the frozen file, never a new draw)
"""
import argparse

import numpy as np
import pandas as pd

from src.data import CLASSES, images_for, work_dir

SEED = 42
TEST_SHARE = VAL_SHARE = 0.2  # 60/20/20 of the patients
MIN_PATIENTS = 2  # per class, in validation and in test
MAX_SEEDS = 100
SPLITS = ["train", "val", "test"]


def random_patient_split(patients, seed):
    """Shuffle the patients with a fixed seed and cut: 20% test, 20% val, the rest train."""
    shuffled = np.random.default_rng(seed).permutation(sorted(patients))
    n_test, n_val = round(len(shuffled) * TEST_SHARE), round(len(shuffled) * VAL_SHARE)
    split_of = {int(p): "test" for p in shuffled[:n_test]}
    split_of.update({int(p): "val" for p in shuffled[n_test:n_test + n_val]})
    split_of.update({int(p): "train" for p in shuffled[n_test + n_val:]})
    return split_of


def patients_per_class(df, split_of):
    df = df.assign(split=df["patient"].map(split_of))
    counts = df.groupby(["split", "folder_cls"])["patient"].nunique().unstack(fill_value=0)
    return counts.reindex(index=SPLITS, columns=CLASSES, fill_value=0)


def make_split(df):
    """Each class needs at least 2 patients in validation and in test, otherwise its F1
    there rests on a single patient. Try seed 42, then 43, 44... and keep the first that
    works. Decided from patient counts only, before any training.
    (StratifiedGroupKFold was dropped: it gave only 3 different splits over 100 seeds and
    always left 1 ACR4 patient in validation or test.)"""
    patients = df["patient"].unique()
    for seed in range(SEED, SEED + MAX_SEEDS):
        split_of = random_patient_split(patients, seed)
        if patients_per_class(df, split_of).loc[["val", "test"]].min().min() >= MIN_PATIENTS:
            return split_of, seed
    raise SystemExit(f"no seed in {SEED}..{SEED + MAX_SEEDS - 1} gives {MIN_PATIENTS} patients "
                     "per class in validation and test")


def freeze_split(data):
    """Draw the split once, from every patient and its classes, and save it.
    Refuses to overwrite: a new draw after seeing results would be cheating."""
    path = work_dir(data) / "patient_split.csv"
    if path.exists():
        raise SystemExit(f"{path} exists: the split is frozen, it is never drawn again.")
    df = images_for(data, "all")
    split_of, seed = make_split(df)
    pd.DataFrame(sorted(split_of.items()), columns=["patient", "split"]).to_csv(path, index=False)
    return df, split_of, f"seed {seed} -> {path}"


def write_splits(data):
    """splits.csv for training, copied from the frozen file. Every selected patient
    must already be in it."""
    frozen = pd.read_csv(work_dir(data) / "patient_split.csv")
    split_of = dict(zip(frozen["patient"], frozen["split"]))
    df = images_for(data, "selected")
    missing = set(df["patient"]) - set(split_of)
    if missing:
        raise SystemExit(f"{len(missing)} selected patients are not in patient_split.csv")
    path = work_dir(data) / "splits.csv"
    frozen.to_csv(path, index=False)
    return df, split_of, f"frozen split -> {path}"


def summary(df, split_of):
    """Images, slices and patients per class in each split (numbers only, no IDs)."""
    df = df.assign(split=df["patient"].map(split_of))
    groups = df.groupby(["split", "folder_cls"])
    images, slices = [n.unstack(fill_value=0).reindex(index=SPLITS, columns=CLASSES, fill_value=0)
                      for n in (groups.size(), groups["slice_id"].nunique())]
    return images, slices, patients_per_class(df, split_of)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    parser.add_argument("--freeze", action="store_true",
                        help="draw the split once from all patients (before the review)")
    args = parser.parse_args()
    df, split_of, where = freeze_split(args.data) if args.freeze else write_splits(args.data)
    images, slices, patients = summary(df, split_of)
    print(f"{where}\nimages:\n{images}\nslices:\n{slices}\npatients:\n{patients}")


if __name__ == "__main__":
    main()
