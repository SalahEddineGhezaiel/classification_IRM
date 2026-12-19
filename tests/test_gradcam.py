import torch

from src.gradcam import gradcam, target_layer
from src.models import SmallCNN, build_resnet18


def test_gradcam_shape_range_and_hooks_removed():
    torch.manual_seed(42)
    x = torch.randn(3, 224, 224)
    # frozen ResNet18: no weight needs a gradient, the map must still be computed
    for model in (SmallCNN(), build_resnet18("none", pretrained=False)):
        cam, cls, probs = gradcam(model, x)
        assert cam.shape == (224, 224)
        assert cam.min() >= 0 and cam.max() <= 1
        assert 0 <= cls < 4 and abs(probs.sum() - 1) < 1e-5
        assert not target_layer(model)._forward_hooks  # no hook left behind

