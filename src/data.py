"""Loading, parsing, preprocessing and the PyTorch Dataset.

parse_name(), get_patient_id() and load_image() are the only functions that
depend on the format of the real data. Everything else uses them.
"""
import re
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]
DATA_DIRS = {"fake": Path("data/fake"), "real": Path("data/raw")}


def work_dir(data):
    """Where scores, selection and splits are stored: kept apart for fake and real."""
    return Path("data/fake") if data == "fake" else Path("data")

# ACR{class}_{patient}{side}_W{phase}_{index}. A few real patients carry a side
# letter (d = droite, g = gauche) after their number: same patient, other breast.
NAME_RE = re.compile(r"^ACR([2-5])_(\d+)([dg]?)_W(\d+)_(\d+)$")


def parse_name(path):
    """Return the fields of a filename as a dict, or None if it does not match."""
    m = NAME_RE.match(Path(path).stem)
    if m is None:
        return None
    cls, patient, side, phase, index = m.groups()
    return {"cls": f"ACR{cls}", "patient": int(patient), "side": side,
            "phase": int(phase), "index": int(index)}


def get_patient_id(path):
    """Patient = the number only. The same number in two classes is the same patient
    (each breast can have its own class), so it must always stay in one split."""
    return parse_name(path)["patient"]


def load_image(path):
    """Load one image as a 2D float32 grayscale array (the real data is 8-bit JPEG)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.float32)


def list_images(data="fake"):
    """One row per image: path, class from the folder, and the parsed filename fields.
    Files that do not match the pattern are skipped (counted by check_format.py)."""
    import pandas as pd
    rows = []
    for cls in CLASSES:
        for path in sorted((DATA_DIRS[data] / cls).glob("*.jpg")):
            fields = parse_name(path)
            if fields is not None:
                rows.append({"path": str(path), "folder_cls": cls, **fields})
    df = pd.DataFrame(rows)
    # slice = class + patient + side + index, across all phases
    df["slice_id"] = (df["folder_cls"] + "_" + df["patient"].astype(str) + df["side"]
                      + "_" + df["index"].astype(str))
    df["case_id"] = df["folder_cls"] + "_" + df["patient"].astype(str)
    return df


# ---------------------------------------------------------------- selection

MIN_SLICES_PER_CASE = 3


def load_selection(data):
    """The manual review (lesion / none / unsure per slice) joined with its score."""
    import pandas as pd
    sel = pd.read_csv(work_dir(data) / "selection.csv", dtype={"side": str},
                      keep_default_na=False)
    sel["slice_id"] = (sel["cls"] + "_" + sel["patient"].astype(str) + sel["side"]
                       + "_" + sel["index"].astype(str))
    sel["case_id"] = sel["cls"] + "_" + sel["patient"].astype(str)
    # keep_default_na=False keeps the side letter "" as text, but it also makes an empty
    # score (slice without W0) text, which turns the whole column into text.
    sel["score"] = pd.to_numeric(sel["score"], errors="coerce")
    return sel


def top_slices(case, n=MIN_SLICES_PER_CASE):
    """The n highest-scoring slices of one case. Slices without a score (no W0) come last;
    among them, the slices nearest the middle index come first (the breast is usually
    largest there). So a case without W0 still gets n slices."""
    middle = case["index"].median()
    ranked = case.assign(rank_score=case["score"].fillna(-np.inf),
                         to_middle=(case["index"] - middle).abs())
    return ranked.sort_values(["rank_score", "to_middle", "index"],
                              ascending=[False, True, True]).head(n)["slice_id"]


def selected_slice_ids(sel):
    """Slices marked lesion or unsure. A case with fewer than 3 such slices also gets its
    3 highest-scoring slices, so no patient disappears. Returns (ids, cases topped up)."""
    keep = set(sel.loc[sel["choice"].isin(["lesion", "unsure"]), "slice_id"])
    topped_up = 0
    for _, g in sel.groupby("case_id"):
        if len(keep & set(g["slice_id"])) < MIN_SLICES_PER_CASE:
            keep |= set(top_slices(g))
            topped_up += 1
    return keep, topped_up


def images_for(data, which="selected"):
    """Images used for training/evaluation: phases after injection only (W0 has no
    contrast). which='selected' keeps the reviewed slices, 'all' keeps every slice."""
    df = list_images(data)
    df = df[df["phase"] > 0]
    if which == "selected":
        ids, _ = selected_slice_ids(load_selection(data))
        df = df[df["slice_id"].isin(ids)]
    df = df.copy()
    df["label"] = df["folder_cls"].map(CLASSES.index)  # the class always comes from the folder
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- preprocessing

IMAGE_SIZE = 224
CLIP_PERCENTILES = (1, 99)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def to_unit_square(img, size=IMAGE_SIZE):
    """Grayscale array -> 1 x size x size tensor in [0, 1].
    Clipping to percentiles removes a few extreme pixels so contrast is set by the tissue.
    Padding (not stretching) keeps the breast's real shape."""
    import torch
    lo, hi = np.percentile(img, CLIP_PERCENTILES)
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    h, w = img.shape
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    img = np.asarray(Image.fromarray(img).resize((new_w, new_h), Image.BILINEAR))
    out = np.zeros((size, size), dtype=np.float32)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    out[top:top + new_h, left:left + new_w] = np.clip(img, 0, 1)
    return torch.from_numpy(out)[None]


def normalize(x):
    """1-channel [0,1] tensor -> 3 channels with ImageNet statistics (what ResNet18 expects)."""
    import torch
    x = x.expand(3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


def preprocess(img):
    """The one preprocessing used by training, evaluation and the app."""
    return normalize(to_unit_square(img))


def build_augment(level):
    """Train only. No vertical flip: a breast upside down is not realistic.
    Horizontal flip is fine: left and right breasts are mirror images."""
    from torchvision.transforms import v2
    if level == "none":
        return None
    steps = [v2.RandomHorizontalFlip(), v2.ColorJitter(brightness=0.1, contrast=0.1)]
    if level == "light":
        steps.insert(1, v2.RandomRotation(10))
    elif level == "strong":  # + small zoom and shift
        steps.insert(1, v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)))
    else:
        raise ValueError(f"unknown augmentation level: {level}")
    return v2.Compose(steps)


class MRIDataset:
    """PyTorch Dataset over a DataFrame with 'path' and 'label' columns."""

    def __init__(self, df, augment=None):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = to_unit_square(load_image(self.paths[i]))
        if self.augment is not None:
            x = self.augment(x).clamp(0, 1)
        return normalize(x), self.labels[i]
