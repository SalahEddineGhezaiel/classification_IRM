"""Enhancement score per slice, to help the manual lesion review.

A lesion usually becomes brighter after contrast injection, so we subtract W0
(before injection) from an early phase after injection and look at how strongly
the breast enhances. The score only orders/helps the review: nothing is removed here.

python -m src.select_slices --data fake
"""
import argparse

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from src.data import list_images, load_image, work_dir

EARLY_PHASE = 1  # first phase after injection; lesions enhance early


def difference(w0, early):
    """Smoothed (early - W0). Smoothing removes pixel noise that would look like enhancement."""
    return gaussian_filter(early - w0, sigma=2)


def breast_mask(w0):
    """Rough breast area: pixels brighter than a fraction of the image maximum.
    Avoids scoring the black background around the breast."""
    smooth = gaussian_filter(w0, sigma=3)
    return smooth > 0.2 * smooth.max()


def enhancement_score(w0, early):
    """99th percentile of the positive difference inside the breast."""
    diff = np.clip(difference(w0, early), 0, None)
    mask = breast_mask(w0)
    return float(np.percentile(diff[mask], 99)) if mask.any() else 0.0


def score_slices(df):
    """One row per slice. A slice without W0 (2 real cases) cannot be subtracted:
    it gets no score and is reviewed on its first phase after injection only."""
    rows = []
    for slice_id, g in df.groupby("slice_id"):
        phases = g.set_index("phase")["path"]
        post = sorted(p for p in phases.index if p > 0)
        if not post:
            continue  # W0 only: nothing after injection to train on
        early_phase = EARLY_PHASE if EARLY_PHASE in phases else post[0]
        w0_path = phases.get(0, "")
        score = np.nan
        if w0_path:
            w0, early = load_image(w0_path), load_image(phases[early_phase])
            if w0.shape == early.shape:
                score = enhancement_score(w0, early)
        first = g.iloc[0]
        rows.append({"slice_id": slice_id, "cls": first["folder_cls"], "patient": first["patient"],
                     "side": first["side"], "index": first["index"], "w0_path": w0_path,
                     "early_path": phases[early_phase], "score": score})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    args = parser.parse_args()
    scores = score_slices(list_images(args.data))
    out = work_dir(args.data) / "scores.csv"
    scores.to_csv(out, index=False)
    print(f"{len(scores)} slices scored -> {out} | without score (no W0 or size mismatch): "
          f"{int(scores['score'].isna().sum())}")
    print(scores.groupby("cls")["score"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
