import hashlib
from pathlib import Path

import pandas as pd
import pytest

from src.data import CLASSES, images_for, work_dir
from src.split import freeze_split, make_split, random_patient_split, write_splits
from src.train import with_splits


def test_no_patient_in_two_splits():
    df = with_splits(images_for("fake", "all"), "fake")
    assert (df.groupby("patient")["split"].nunique() == 1).all()


def test_no_duplicate_file_in_two_splits():
    df = with_splits(images_for("fake", "selected"), "fake")
    df["md5"] = [hashlib.md5(Path(p).read_bytes()).hexdigest() for p in df["path"]]
    assert (df.groupby("md5")["split"].nunique() == 1).all()


def test_all_classes_in_every_split():
    df = with_splits(images_for("fake", "selected"), "fake")
    for split in ["train", "val", "test"]:
        assert set(df.loc[df["split"] == split, "folder_cls"]) == set(CLASSES)


def test_same_seed_same_split():
    patients = images_for("fake", "all")["patient"].unique()
    assert random_patient_split(patients, 42) == random_patient_split(patients, 42)
    assert random_patient_split(patients, 42) != random_patient_split(patients, 43)
    df = images_for("fake", "all")
    assert make_split(df) == make_split(df)


def test_each_patient_in_exactly_one_set():
    frozen = pd.read_csv(work_dir("fake") / "patient_split.csv")
    assert frozen["patient"].is_unique
    assert set(frozen["split"]) == {"train", "val", "test"}
    assert set(frozen["patient"]) == set(images_for("fake", "all")["patient"])


def test_at_least_2_patients_per_class_in_val_and_test():
    df = with_splits(images_for("fake", "all"), "fake")
    counts = df.groupby(["split", "folder_cls"])["patient"].nunique()
    assert counts.loc[["val", "test"]].min() >= 2


def test_frozen_split_is_reused_never_redrawn():
    with pytest.raises(SystemExit):
        freeze_split("fake")  # the file exists: no new draw
    write_splits("fake")
    frozen = pd.read_csv(work_dir("fake") / "patient_split.csv")
    splits = pd.read_csv(work_dir("fake") / "splits.csv")
    assert frozen.equals(splits)
