import numpy as np
import pandas as pd

from src.data import (get_patient_id, parse_name, selected_slice_ids, to_unit_square,
                      preprocess)


def test_parse_name():
    assert parse_name("ACR3_12_W4_7.jpg") == {"cls": "ACR3", "patient": 12, "side": "",
                                              "phase": 4, "index": 7}
    assert parse_name("x/ACR3_5g_W0_10.jpg")["side"] == "g"
    assert get_patient_id("ACR3_5d_W0_10.jpg") == 5  # side letter is not part of the patient
    for bad in ["ACR1_3_W0_1.jpg", "ACR3_3_W0.jpg", "acr3_3_W0_1.jpg", "ACR3_3x_W0_1.jpg"]:
        assert parse_name(bad) is None


def test_preprocess_shape_and_padding():
    img = np.random.default_rng(0).uniform(0, 255, (100, 50)).astype(np.float32)
    x = to_unit_square(img)
    assert x.shape == (1, 224, 224) and x.min() >= 0 and x.max() <= 1
    assert x[0, :, :50].abs().sum() == 0  # tall image -> padded left and right, not stretched
    assert preprocess(img).shape == (3, 224, 224)


def test_top_up_keeps_every_case():
    sel = pd.DataFrame({"slice_id": list("abcdef"), "case_id": ["c1"] * 4 + ["c2"] * 2,
                        "choice": ["lesion", "lesion", "lesion", "none", "none", "none"],
                        "score": [1, 2, 3, 4, 5, 6]})
    ids, topped_up = selected_slice_ids(sel)
    assert ids == set("abcef") and topped_up == 1
