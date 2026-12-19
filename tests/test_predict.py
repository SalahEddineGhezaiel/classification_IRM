import io

import numpy as np
import pytest
import torch

from src.data import images_for
from src.predict import FINAL_MODEL, load_final, predict
from src.train import make_loader, predict_probs, with_splits


@pytest.fixture(scope="module")
def model_and_ckpt():
    if not FINAL_MODEL.exists():
        pytest.skip("train a fake model first: python -m src.train --config ...")
    return load_final()


def test_app_predicts_like_evaluate(model_and_ckpt):
    """Same preprocessing and same model: the app and evaluate.py must give the same scores."""
    model, ckpt = model_and_ckpt
    df = with_splits(images_for("fake", "selected"), "fake")
    part = df[df["split"] == "val"].head(8).reset_index(drop=True)
    cfg = {**ckpt["config"], "num_workers": 0}
    expected, _ = predict_probs(model, make_loader(part, cfg), torch.device("cpu"))
    got = np.array([list(predict(model, p)["scores"].values()) for p in part["path"]])
    assert np.allclose(got, expected, atol=1e-5)


def test_invalid_file_raises(model_and_ckpt):
    with pytest.raises(Exception):
        predict(model_and_ckpt[0], io.BytesIO(b"not an image"))
