import numpy as np
import pandas as pd

from src.data import (corner_text, get_patient_id, mask_text, nearly_empty, orient, parse_name,
                      preprocess, selected_slice_ids, to_unit_square)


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
                        "index": [1, 2, 3, 4, 1, 2], "score": [1, 2, 3, 4, 5, 6]})
    ids, topped_up = selected_slice_ids(sel)
    assert ids == set("abcef") and topped_up == 1


def test_case_without_w0_all_none_still_gets_3_slices(tmp_path, monkeypatch):
    """Empty scores in selection.csv (no W0) must be read as NaN, not crash the top-up."""
    import src.data as data
    rows = ["cls,patient,side,index,choice,score"]
    rows += [f"ACR5,7,,{i},none," for i in range(1, 8)]           # no W0: no score
    rows += [f"ACR2,7,,{i},lesion,{10 * i}" for i in range(1, 5)]  # a normal case
    (tmp_path / "selection.csv").write_text("\n".join(rows) + "\n")
    monkeypatch.setattr(data, "work_dir", lambda d: tmp_path)
    sel = data.load_selection("fake")
    assert sel["score"].dtype.kind == "f"
    ids, topped_up = selected_slice_ids(sel)
    assert {i for i in ids if i.startswith("ACR5")} == {"ACR5_7_3", "ACR5_7_4", "ACR5_7_5"}
    assert topped_up == 1


def breast(text="right", width=226):
    """Chest bright at the top left and tissue in the middle, text in one bottom corner."""
    img = np.zeros((311, width), np.float32)
    img[:60, :60] = 150
    img[60:200, 50:150] = 80
    if text == "right":
        img[-27:-19, -30:] = img[-11:, -80:-2] = 255  # sizes measured on the real images
    if text == "left":
        img[-12:, 8:136] = 255
    return img


def test_orient_puts_chest_left():
    img = breast()
    assert np.array_equal(orient(img), img)
    assert np.array_equal(orient(img[:, ::-1]), img)
    no_text = breast(text=None)  # brightness decides
    assert np.array_equal(orient(no_text[:, ::-1]), no_text)


def test_orient_is_the_same_for_all_phases():
    """The text decides, even when one phase has a misleading brightness."""
    phase = breast()[:, ::-1].copy()  # chest right, text left: must be flipped
    dark_chest = phase.copy()
    dark_chest[:60, -60:] = 5
    dark_chest[:60, :60] = 20
    for p in (phase, dark_chest):
        assert np.array_equal(orient(p), p[:, ::-1])


def test_mask_text_removes_text_only():
    for text in ("left", "right"):
        img = breast(text)
        masked = mask_text(img)
        assert corner_text(img) != (0, 0) and masked[-34:].max() == 0  # nothing else is there
        assert np.array_equal(masked[:-34], img[:-34])
    assert img[-1].max() == 255  # the original image is not modified


def test_model_input_does_not_reveal_side_or_text():
    right_breast = breast("right")
    left_breast = breast("left")[:, ::-1].copy()  # text now bottom right...
    left_breast[-31:] = breast("left")[-31:]      # ...real layout: chest right, text left
    assert np.array_equal(preprocess(right_breast), preprocess(left_breast))


def test_nearly_empty_ignores_the_text():
    only_text = np.zeros((311, 226), np.float32)
    only_text[-12:, 8:136] = 255
    assert nearly_empty(only_text) and not nearly_empty(breast())


def test_augmentation_never_flips():
    import torch
    from src.data import build_augment
    x = torch.zeros(1, 224, 224)
    x[:, 80:140, 30:60] = 1  # bright on the left only
    for level in ("light", "strong"):
        for _ in range(20):
            y = build_augment(level)(x)
            assert y[..., :112].sum() > y[..., 112:].sum()
