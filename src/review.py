"""Local window to mark, slice by slice, whether a lesion is visible.

Shows W0 (before injection), the early phase after injection and their difference.
Keys: L = lesion visible, N = no visible lesion, U = unsure, B = go back.
Saves after every slice, so it can be closed and resumed at any time.
The class and patient are hidden so the choice is not influenced by the label.

python -m src.select_slices --data real   (once, computes the scores)
python -m src.review --data real
"""
import argparse

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import load_image, work_dir
from src.select_slices import difference

CHOICES = {"l": "lesion", "n": "none", "u": "unsure"}
COLUMNS = ["cls", "patient", "side", "index", "choice", "score"]


def free_keys():
    """Matplotlib uses some letters as shortcuts (l = log scale...): remove ours."""
    ours = {"l", "L", "n", "N", "u", "U", "b", "B"}
    for name in [k for k in matplotlib.rcParams if k.startswith("keymap.")]:
        matplotlib.rcParams[name] = [k for k in matplotlib.rcParams[name] if k not in ours]


def load_selection(path):
    if path.exists():
        return pd.read_csv(path, dtype={"side": str}, keep_default_na=False)
    return pd.DataFrame(columns=COLUMNS)


def read_scores(data):
    return pd.read_csv(work_dir(data) / "scores.csv", dtype={"side": str, "w0_path": str},
                       keep_default_na=False, na_values={"score": [""]})


class Reviewer:
    def __init__(self, scores, out_path):
        # Random but fixed order, so classes and patients are mixed.
        self.scores = scores.sample(frac=1, random_state=42).reset_index(drop=True)
        # One colour scale for every difference image: otherwise a weak slice is rescaled
        # to its own maximum and looks as bright as a strong one.
        self.diff_vmax = float(np.nanpercentile(scores["score"], 95))
        self.out_path = out_path
        self.selection = load_selection(out_path)
        self.pos = self.next_unreviewed(0)  # resume where the last session stopped
        self.fig, self.axes = plt.subplots(1, 3, figsize=(13, 5))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def show(self):
        for ax in self.axes:
            ax.clear()
            ax.axis("off")
        if self.pos >= len(self.scores):
            self.fig.suptitle(f"Finished: {len(self.selection)} slices reviewed. Close the window.")
            self.fig.canvas.draw_idle()
            return
        row = self.scores.iloc[self.pos]
        early = load_image(row["early_path"])
        w0 = load_image(row["w0_path"]) if row["w0_path"] else None  # 2 real cases have no W0
        vmax = max(early.max(), w0.max() if w0 is not None else 0)  # same scale for both
        self.axes[1].imshow(early, cmap="gray", vmin=0, vmax=vmax)
        self.axes[1].set_title("early phase (after injection)")
        if w0 is None:
            self.axes[0].set_title("no W0 for this slice")
        else:
            self.axes[0].imshow(w0, cmap="gray", vmin=0, vmax=vmax)
            self.axes[0].set_title("W0 (before injection)")
            if w0.shape == early.shape:
                self.axes[2].imshow(np.clip(difference(w0, early), 0, None), cmap="hot",
                                    vmin=0, vmax=self.diff_vmax)
                self.axes[2].set_title(f"difference (score {row['score']:.0f})")
        n_done = len(self.selection)
        self.fig.suptitle(f"Slice {n_done + 1} / {len(self.scores)}   "
                          "L = lesion   N = none   U = unsure   B = back")
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        key = (event.key or "").lower()
        if key == "b" and len(self.selection) > 0:
            # Remove the last saved choice and show that slice again.
            last = self.selection.iloc[-1]
            self.selection = self.selection.iloc[:-1]
            match = self.scores[(self.scores["cls"] == last["cls"])
                                & (self.scores["patient"] == int(last["patient"]))
                                & (self.scores["side"] == last["side"])
                                & (self.scores["index"] == int(last["index"]))]
            self.pos = int(match.index[0])
        elif key in CHOICES and self.pos < len(self.scores):
            row = self.scores.iloc[self.pos]
            new = pd.DataFrame([{**{c: row[c] for c in COLUMNS if c in row}, "choice": CHOICES[key]}])
            self.selection = pd.concat([self.selection, new], ignore_index=True)
            self.pos = self.next_unreviewed(self.pos + 1)
        else:
            return
        self.selection[COLUMNS].to_csv(self.out_path, index=False)  # save after every slice
        self.show()

    def next_unreviewed(self, start):
        done = set(zip(self.selection["cls"], self.selection["patient"].astype(int),
                       self.selection["side"], self.selection["index"].astype(int)))
        for i in range(start, len(self.scores)):
            r = self.scores.iloc[i]
            if (r["cls"], r["patient"], r["side"], r["index"]) not in done:
                return i
        return len(self.scores)


def simulate_review(scores, out_path):
    """Fake data only: write the choices a perfect reviewer would make (from truth.csv),
    so the rest of the pipeline can be tested without clicking through every slice."""
    truth = pd.read_csv(work_dir("fake") / "truth.csv")
    merged = scores.merge(truth, on=["cls", "patient", "index"])
    merged["choice"] = np.where(merged["lesion"], "lesion", "none")
    merged[COLUMNS].to_csv(out_path, index=False)
    print(f"simulated review: {merged['choice'].value_counts().to_dict()} -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    parser.add_argument("--simulate", action="store_true", help="fake data only")
    args = parser.parse_args()
    if args.simulate:
        if args.data != "fake":
            raise SystemExit("--simulate is for fake data only: the real review is done by hand.")
        scores = read_scores("fake")
        simulate_review(scores, work_dir("fake") / "selection.csv")
        return
    scores = read_scores(args.data)
    free_keys()
    reviewer = Reviewer(scores, work_dir(args.data) / "selection.csv")
    reviewer.show()
    plt.show()


if __name__ == "__main__":
    main()
