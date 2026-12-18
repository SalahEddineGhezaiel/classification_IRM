"""Format check of a dataset. Prints numbers and masked patterns only, never a
real filename, so it is safe to run on the real data.

python -m src.check_format --data real
"""
import argparse
import re
from collections import Counter

import numpy as np
from PIL import Image

from src.data import CLASSES, DATA_DIRS, list_images, load_image, parse_name


def mask(text):
    """Letters become A, digits become 9: shows the pattern, hides the IDs."""
    return re.sub(r"\d", "9", re.sub(r"[A-Za-z]", "A", text))


def check_files(root):
    files = [p for p in root.rglob("*") if p.is_file()]
    print("files per folder:", Counter(p.parent.relative_to(root).as_posix() for p in files))
    print("extensions:", Counter(p.suffix for p in files))
    bad = [p for p in files if parse_name(p) is None]
    print(f"not matching the pattern: {len(bad)} / {len(files)}",
          Counter(mask(p.stem) for p in bad).most_common(5))
    wrong = [p for p in files if parse_name(p) and parse_name(p)["cls"] != p.parent.name]
    print("class in name differs from folder:", len(wrong))


def check_structure(df):
    print("images per class:", df["folder_cls"].value_counts().sort_index().to_dict())
    print("patients per class:", df.groupby("folder_cls")["patient"].nunique().to_dict())
    n_cls = df.groupby("patient")["folder_cls"].nunique()
    print("patient numbers in several classes:", int((n_cls > 1).sum()),
          "of", len(n_cls), "| distribution:", n_cls.value_counts().sort_index().to_dict())
    print("phases seen:", sorted(int(p) for p in df["phase"].unique()))
    print("phases per case:", Counter(tuple(int(p) for p in sorted(g.unique()))
                                      for _, g in df.groupby("case_id")["phase"]))
    per_case = df.groupby("case_id")["slice_id"].nunique()
    print("slices per case: min", per_case.min(), "median", per_case.median(), "max", per_case.max())
    phases_per_slice = df.groupby("slice_id")["phase"].nunique()
    n_phases = df.groupby("case_id")["phase"].nunique()
    expected = df.drop_duplicates("slice_id").set_index("slice_id")["case_id"].map(n_phases)
    print("slices missing a phase of their case:", int((phases_per_slice < expected.loc[phases_per_slice.index]).sum()),
          "of", len(phases_per_slice))


def check_images(df, rng):
    sizes, modes = Counter(), Counter()
    for path in df["path"]:
        with Image.open(path) as img:
            sizes[img.size] += 1
            modes[img.mode] += 1
    print("sizes (w, h):", sizes.most_common(8), "| distinct:", len(sizes))
    print("modes:", modes)

    # Brightness per phase on a sample of slices: is W0 comparable to the others?
    slices = df.groupby("slice_id").filter(lambda g: 0 in set(g["phase"]))
    ids = rng.choice(slices["slice_id"].unique(), size=min(300, slices["slice_id"].nunique()),
                     replace=False)
    means = {}
    for sid in ids:
        for _, row in slices[slices["slice_id"] == sid].iterrows():
            means.setdefault(row["phase"], []).append(load_image(row["path"]).mean())
    print("mean intensity per phase:",
          {f"W{k}": round(float(np.mean(v)), 1) for k, v in sorted(means.items())})

    # Same index = same slice in every phase? Compare W0 with W1 of the same slice
    # versus W1 of another slice of the same case (same size only).
    same, other = [], []
    for sid in ids[:150]:
        g = slices[slices["slice_id"] == sid].set_index("phase")
        if 1 not in g.index:
            continue
        neighbours = slices[(slices["case_id"] == g["case_id"].iloc[0])
                            & (slices["phase"] == 1) & (slices["slice_id"] != sid)]
        if neighbours.empty:
            continue
        w0, w1 = load_image(g.loc[0, "path"]), load_image(g.loc[1, "path"])
        wx = load_image(neighbours.sample(1, random_state=0)["path"].iloc[0])
        if w0.shape == w1.shape:
            same.append(np.corrcoef(w0.ravel(), w1.ravel())[0, 1])
        if w0.shape == wx.shape:
            other.append(np.corrcoef(w0.ravel(), wx.ravel())[0, 1])
    print(f"correlation W0/W1 same index: median {np.median(same):.3f} (n={len(same)}) | "
          f"other index: median {np.median(other):.3f} (n={len(other)})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    args = parser.parse_args()
    check_files(DATA_DIRS[args.data])
    df = list_images(args.data)
    check_structure(df)
    check_images(df, np.random.default_rng(42))


if __name__ == "__main__":
    main()
