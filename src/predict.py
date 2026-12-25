"""Load the final model once and predict one image. Used by the Streamlit app.

python -m src.predict path/to/image.jpg
"""
import sys
from pathlib import Path

from src.data import CLASSES, load_image, normalize, to_unit_square
from src.evaluate import load_model
from src.gradcam import gradcam

# Chosen in 3B on real validation macro-F1, before the test set was used (docs/decisions.md).
FINAL_MODEL = Path("models/real/e2_resnet18_frozen.pt")


def load_final(path=FINAL_MODEL):
    """CPU is enough for one image and keeps the GPU free."""
    return load_model(path, "cpu")


def predict(model, image_file):
    """image_file: a path or an open file. Same preprocessing as training and evaluate.py.
    Returns the class, the 4 scores, the 224x224 gray image and its Grad-CAM map."""
    gray = to_unit_square(load_image(image_file))  # raises if the file is not an image
    cam, idx, probs = gradcam(model, normalize(gray))
    return {"class": CLASSES[idx], "scores": dict(zip(CLASSES, probs.tolist())),
            "gray": gray[0].numpy(), "cam": cam}


if __name__ == "__main__":
    model, ckpt = load_final()
    result = predict(model, sys.argv[1])
    print(f"model {ckpt['config']['name']} ({ckpt['data'].upper()} data) -> {result['class']}",
          {c: round(p, 3) for c, p in result["scores"].items()})
