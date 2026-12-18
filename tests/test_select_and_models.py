import pandas as pd
import torch

from src.data import work_dir
from src.models import SmallCNN, build_resnet18, set_train_mode


def test_lesion_slices_score_highest():
    scores = pd.read_csv(work_dir("fake") / "scores.csv")
    truth = pd.read_csv(work_dir("fake") / "truth.csv")
    m = scores.merge(truth, on=["cls", "patient", "index"])
    # every lesion slice scores above every slice without lesion
    assert m.loc[m["lesion"], "score"].min() > m.loc[~m["lesion"], "score"].max()


def test_models_output_4_scores():
    x = torch.randn(2, 3, 224, 224)
    assert SmallCNN()(x).shape == (2, 4)
    assert build_resnet18(pretrained=False)(x).shape == (2, 4)


def test_frozen_resnet_only_head_trains_and_bn_stays_eval():
    model = build_resnet18("none", pretrained=False)
    trainable = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"fc"}
    set_train_mode(model)
    assert not model.bn1.training and model.fc.training
    model = build_resnet18("layer4", pretrained=False)
    set_train_mode(model)
    assert model.layer4[1].bn2.training and not model.layer3[1].bn2.training
