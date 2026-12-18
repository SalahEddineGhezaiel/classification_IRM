import hashlib
from pathlib import Path

from src.data import CLASSES, images_for
from src.split import assign_splits, make_split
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
    df = images_for("fake", "selected")
    assert assign_splits(df, 5) == assign_splits(df, 5)
    assert make_split(df)[:2] == make_split(df)[:2]


def test_at_least_2_patients_per_class_in_val_and_test():
    df = images_for("fake", "selected")
    _, _, counts = make_split(df)
    assert counts.loc[["val", "test"]].min().min() >= 2
