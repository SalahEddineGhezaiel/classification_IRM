"""The two architectures: a small CNN learned from scratch, and ResNet18 pretrained on ImageNet."""
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

N_CLASSES = 4


def conv_block(c_in, c_out):
    """Conv 3x3 finds local patterns, BatchNorm stabilises training,
    ReLU adds non-linearity, MaxPool halves the size so later layers see larger areas."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64),
                                      conv_block(64, 128), conv_block(128, 256))
        # Global average pooling: one number per filter, far fewer weights than Flatten.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)  # against overfitting on a small dataset
        self.fc = nn.Linear(256, N_CLASSES)

    def forward(self, x):
        return self.fc(self.dropout(self.pool(self.features(x)).flatten(1)))


def build_resnet18(unfreeze="none", pretrained=True):
    """ImageNet ResNet18 with a new 4-class head.
    unfreeze='none': only the head learns. 'layer4': the last block learns too."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    for p in model.parameters():
        p.requires_grad = False
    if unfreeze == "layer4":
        for p in model.layer4.parameters():
            p.requires_grad = True
    elif unfreeze != "none":
        raise ValueError(f"unknown unfreeze: {unfreeze}")
    model.fc = nn.Linear(model.fc.in_features, N_CLASSES)  # new head, trainable
    return model


def build_model(cfg, pretrained=True):
    if cfg["model"] == "small_cnn":
        return SmallCNN(cfg.get("dropout", 0.3))
    if cfg["model"] == "resnet18":
        return build_resnet18(cfg.get("unfreeze", "none"), pretrained)
    raise ValueError(f"unknown model: {cfg['model']}")


def set_train_mode(model):
    """model.train(), but frozen BatchNorm layers stay in eval mode:
    in train mode their running mean/variance would still change even if frozen."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()
