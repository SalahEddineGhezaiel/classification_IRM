"""Generate a small fake dataset with the same folders and filenames as the real one.
Only used to test the code. Results on it mean nothing.

python -m src.make_fake_data
"""
import numpy as np
import pandas as pd
from PIL import Image

from src.data import CLASSES, DATA_DIRS

SEED = 42
N_PATIENTS = {"ACR2": 14, "ACR3": 13, "ACR4": 11, "ACR5": 9}  # uneven on purpose
FIRST_NUMBER = {"ACR2": 1, "ACR3": 11, "ACR4": 21, "ACR5": 27}  # overlaps = shared patients
NO_W0_CASE = ("ACR5", 35)
N_SLICES, N_PHASES = 6, 4  # W0 (before injection) to W3


def draw_shape(cls, size):
    """A different shape per class, so a model can learn something."""
    yy, xx = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    if cls == "ACR2":
        return (xx**2 + yy**2) < 0.8                       # disc
    if cls == "ACR3":
        return (np.abs(xx) < 0.7) & (np.abs(yy) < 0.7)     # square
    if cls == "ACR4":
        return (yy > -0.8) & (np.abs(xx) < (yy + 0.8) / 2)  # triangle
    return (np.abs(xx) < 0.25) | (np.abs(yy) < 0.25)       # cross


def make_slice(cls, rng, has_lesion, height, width):
    """Return the N_PHASES images of one slice. The shape is bright only after W0."""
    yy, xx = np.mgrid[0:height, 0:width]
    breast = ((xx / width - 0.5) ** 2 / 0.2 + (yy / height - 0.6) ** 2 / 0.3) < 1
    base = 60 + 40 * breast + rng.normal(0, 8, (height, width))
    size = rng.integers(28, 40)
    top, left = rng.integers(height // 3, height - size - 10), rng.integers(10, width - size - 10)
    images = []
    for phase in range(N_PHASES):
        img = base + 50 * phase * breast / N_PHASES + rng.normal(0, 6, (height, width))
        if has_lesion and phase > 0:
            img[top:top + size, left:left + size] += 90 * draw_shape(cls, size)
        images.append(np.clip(img, 0, 255).astype(np.uint8))
    return images


def main():
    rng = np.random.default_rng(SEED)
    truth = []
    for cls in CLASSES:
        folder = DATA_DIRS["fake"] / cls
        folder.mkdir(parents=True, exist_ok=True)
        for patient in range(FIRST_NUMBER[cls], FIRST_NUMBER[cls] + N_PATIENTS[cls]):
            height, width = rng.integers(140, 180), rng.integers(110, 140)  # sizes vary
            lesion_slices = set(rng.choice(N_SLICES, size=3, replace=False))
            for index in range(1, N_SLICES + 1):
                has_lesion = (index - 1) in lesion_slices
                truth.append({"cls": cls, "patient": patient, "index": index, "lesion": has_lesion})
                for phase, img in enumerate(make_slice(cls, rng, has_lesion, height, width)):
                    if phase == 0 and (cls, patient) == NO_W0_CASE:
                        continue  # like 2 real cases: no image before injection
                    Image.fromarray(img).save(folder / f"{cls}_{patient}_W{phase}_{index}.jpg")
    # Hidden ground truth, only used by tests to check select_slices.py
    pd.DataFrame(truth).to_csv(DATA_DIRS["fake"] / "truth.csv", index=False)
    print(f"fake dataset: {len(truth)} slices -> {DATA_DIRS['fake']}")


if __name__ == "__main__":
    main()
