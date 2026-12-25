"""Loading, parsing, preprocessing and the PyTorch Dataset.

parse_name(), get_patient_id() and load_image() are the only functions that
depend on the format of the real data. Everything else uses them.
"""
import re
from concurrent.futures import ThreadPoolExecutor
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
    contrast). which='selected' keeps the reviewed slices, 'all' keeps every slice.
    Nearly empty images are removed in both cases."""
    df = list_images(data)
    df = df[df["phase"] > 0]
    if which == "selected":
        ids, _ = selected_slice_ids(load_selection(data))
        df = df[df["slice_id"].isin(ids)]
    with ThreadPoolExecutor(4) as pool:  # reads every image: 4 threads to save time
        empty = list(pool.map(lambda path: nearly_empty(load_image(path)), df["path"]))
    df = df[~np.array(empty)].copy()
    df["label"] = df["folder_cls"].map(CLASSES.index)  # the class always comes from the folder
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- preprocessing

IMAGE_SIZE = 224
CLIP_PERCENTILES = (1, 99)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# Text burned into the bottom of the real images (311 rows high), measured in 3A over all
# images: up to 27 rows x 30 columns in a corner, and a line 12 rows high along the bottom.
# Written as shares of the image size, with a margin (JPEG spreads text over 8x8 blocks).
TEXT_STRIP = 18 / 311                  # rows hidden over the whole width
TEXT_CORNER = (34 / 311, 42 / 226)     # rows, columns hidden in both bottom corners
TEXT_LEVEL, TEXT_SHARE = 120, 0.03     # corner with text: >= 10% bright pixels, else <= 1.1%


def corner_text(img):
    """Share of bright pixels in the bottom left and bottom right corners."""
    h, w = img.shape
    rows, cols = max(1, round(h * 15 / 311)), max(1, round(w * 50 / 226))
    corner = img[-rows:] > TEXT_LEVEL
    return float(corner[:, :cols].mean()), float(corner[:, -cols:].mean())


def chest_sides(img):
    """Mean brightness of the top left and top right corners: the chest is the bright one."""
    h, w = img.shape
    rows, cols = max(1, round(h * 60 / 311)), max(1, round(w * 40 / 226))
    return float(img[:rows, :cols].mean()), float(img[:rows, -cols:].mean())


def chest_on_right(img):
    """The two breasts of one MRI were cut into two images, so the text and the chest are
    always in opposite corners. The text is used first because it is the same in every phase
    of a slice, so a slice is never flipped in one phase only. Brightness alone is wrong on
    0.6% of the images (mostly W0 and W1). It is only used for an image without text."""
    left, right = corner_text(img)
    if (left > TEXT_SHARE) != (right > TEXT_SHARE):
        return left > right
    top_left, top_right = chest_sides(img)
    return top_right > top_left


def orient(img):
    """Flip if needed so the chest is always on the left: left and right breasts then look
    alike, and the side can no longer reveal the class. Needs the text: run before mask_text."""
    return img[:, ::-1] if chest_on_right(img) else img


def mask_text(img):
    """Hide the burned-in text. The same area is hidden on every image, with or without text,
    otherwise the black area itself would reveal which text was there."""
    h, w = img.shape
    img = img.copy()
    img[-int(np.ceil(h * TEXT_STRIP)):] = 0
    rows, cols = int(np.ceil(h * TEXT_CORNER[0])), int(np.ceil(w * TEXT_CORNER[1]))
    img[-rows:, :cols] = 0
    img[-rows:, -cols:] = 0
    return img


DARK_LEVEL, MIN_VISIBLE = 20, 0.01


def nearly_empty(img):
    """True if almost nothing is left once the text is hidden: under 1% of the pixels are
    brighter than 20 out of 255. Looks at the pixels only, never at the class. In the real
    data one image has 0% and every other one has at least 9%, so the limit is not delicate."""
    return bool((mask_text(img) > DARK_LEVEL).mean() < MIN_VISIBLE)


def to_unit_square(img, size=IMAGE_SIZE):
    """Grayscale array -> 1 x size x size tensor in [0, 1].
    Orientation and text come first, so the text does not change the percentiles.
    Clipping to percentiles removes a few extreme pixels so contrast is set by the tissue.
    Padding (not stretching) keeps the breast's real shape."""
    import torch
    img = mask_text(orient(img))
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
    """Train only. No flip at all: every image is oriented the same way (chest at the top
    left), so a flipped image would show an orientation that never appears."""
    from torchvision.transforms import v2
    if level == "none":
        return None
    steps = [v2.ColorJitter(brightness=0.1, contrast=0.1)]
    if level == "light":
        steps.insert(0, v2.RandomRotation(10))
    elif level == "strong":  # + small zoom and shift
        steps.insert(0, v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)))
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
