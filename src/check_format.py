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


def thumbnail(path, size=32):
    """Small zero-mean, unit-norm version of an image: a dot product between two
    thumbnails is their correlation, so all pairs can be compared quickly."""
    with Image.open(path) as img:
        t = np.asarray(img.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32).ravel()
    t = t - t.mean()
    return t / max(np.linalg.norm(t), 1e-6)


def check_cross_class(df, near=0.99):
    """Images that appear in more than one class folder, as exact copies (file hash) or
    near-identical images (thumbnail correlation >= near). Same-patient pairs (the two
    breasts of one patient can have different classes) are reported apart from
    different-patient pairs. Prints counts only."""
    import hashlib
    df = df.reset_index(drop=True)
    df["md5"] = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in df["path"]]
    groups = df.groupby("md5").filter(lambda g: g["folder_cls"].nunique() > 1).groupby("md5")
    same = sum(g["patient"].nunique() == 1 for _, g in groups)
    print(f"exact copies in several classes: {sum(len(g) for _, g in groups)} images in "
          f"{groups.ngroups} groups | same patient: {same} groups, different patients: "
          f"{groups.ngroups - same} groups")

    # Same patient, phase and index in two classes: full-resolution correlation.
    keys = ["patient", "phase", "index"]
    multi = df.groupby(keys).filter(lambda g: g["folder_cls"].nunique() > 1)
    corrs = []
    for _, g in multi.groupby(keys):
        a, b = (load_image(p) for p in g.drop_duplicates("folder_cls")["path"].iloc[:2])
        h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])  # widths 226/227
        corrs.append(np.corrcoef(a[:h, :w].ravel(), b[:h, :w].ravel())[0, 1])
    corrs = np.array(corrs) if corrs else np.zeros(1)
    print(f"same patient+phase+index in two classes: {len(multi.groupby(keys))} pairs | "
          f"correlation median {np.median(corrs):.3f}, max {corrs.max():.3f}, "
          f">= {near}: {int((corrs >= near).sum())}")

    # All pairs across classes, on thumbnails.
    thumbs = np.stack([thumbnail(p) for p in df["path"]])
    cls, patient = df["folder_cls"].values, df["patient"].values
    pairs_same, pairs_diff, images = 0, 0, set()
    for start in range(0, len(df), 1000):
        sim = thumbs[start:start + 1000] @ thumbs.T
        i, j = np.nonzero(sim >= near)
        i = i + start
        keep = (i < j) & (cls[i] != cls[j])
        i, j = i[keep], j[keep]
        pairs_same += int((patient[i] == patient[j]).sum())
        pairs_diff += int((patient[i] != patient[j]).sum())
        images |= set(i) | set(j)
    print(f"near-identical across classes (thumbnail corr >= {near}): {len(images)} images | "
          f"pairs same patient: {pairs_same}, different patients: {pairs_diff}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    args = parser.parse_args()
    check_files(DATA_DIRS[args.data])
    df = list_images(args.data)
    check_structure(df)
    check_images(df, np.random.default_rng(42))
    check_cross_class(df)


if __name__ == "__main__":
    main()
