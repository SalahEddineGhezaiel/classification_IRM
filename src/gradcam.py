"""Grad-CAM written by hand: which areas of the image pushed the model towards a class.

Idea: take the feature maps of the last convolutional block (they still have a spatial
layout, 7x7 for ResNet18, 14x14 for SmallCNN). Weigh each map by how much the class score
changes when that map changes (the average gradient). Sum, keep the positive part, resize.
A map is a hint about what the model used, not a medically validated lesion location.
"""
import numpy as np
import torch
import torch.nn.functional as F

from src.models import SmallCNN


def target_layer(model):
    """Last convolutional block: the deepest layer that still keeps a spatial layout."""
    return model.features[-1] if isinstance(model, SmallCNN) else model.layer4[-1]


def gradcam(model, x, class_idx=None):
    """x: one preprocessed image, 3 x H x W. Returns (H x W map in [0, 1], class index, probs)."""
    saved = {}

    def keep(module, inputs, output):
        saved["maps"] = output
        output.register_hook(lambda grad: saved.__setitem__("grads", grad))

    handle = target_layer(model).register_forward_hook(keep)
    model.eval()
    try:
        # With a frozen backbone no weight needs a gradient, so ask for one on the input:
        # otherwise no gradient would flow back to the feature maps.
        x = x[None].clone().requires_grad_(True)
        logits = model(x)
        probs = torch.softmax(logits, 1)[0].detach()
        if class_idx is None:
            class_idx = int(probs.argmax())
        model.zero_grad()
        logits[0, class_idx].backward()
    finally:
        handle.remove()

    weights = saved["grads"].mean(dim=(2, 3), keepdim=True)  # one weight per feature map
    cam = F.relu((weights * saved["maps"]).sum(1, keepdim=True))  # positive evidence only
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam, class_idx, probs.cpu().numpy()


def overlay(gray, cam, alpha=0.4):
    """Gray image in [0, 1] + heat map -> RGB image in [0, 1], for display."""
    import matplotlib
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    return np.clip((1 - alpha) * np.stack([gray] * 3, -1) + alpha * heat, 0, 1)


def save_examples(name, data, split, per_class=2, n_errors=4):
    """Grid of Grad-CAM maps: up to `per_class` correct images per class and `n_errors`
    errors. It shows MRI images, so it goes in outputs/private/ (git-ignored)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    from src.data import CLASSES, images_for, load_image, normalize, to_unit_square
    from src.evaluate import load_model
    from src.train import with_splits

    model, _ = load_model(Path("models") / data / f"{name}.pt")  # CPU is enough here
    df = with_splits(images_for(data, "selected"), data)
    part = df[df["split"] == split].sample(frac=1, random_state=42)  # fixed random order
    picked, errors = {c: [] for c in range(len(CLASSES))}, []
    for path, label in zip(part["path"], part["label"]):
        if len(errors) >= n_errors and all(len(v) >= per_class for v in picked.values()):
            break
        gray = to_unit_square(load_image(path))
        cam, pred, probs = gradcam(model, normalize(gray))
        item = (gray[0].numpy(), cam, label, pred, probs[pred])
        if pred == label and len(picked[label]) < per_class:
            picked[label].append(item)
        elif pred != label and len(errors) < n_errors:
            errors.append(item)
    items = [i for v in picked.values() for i in v] + errors
    if not items:
        raise SystemExit("no image in this split")
    cols = 4
    fig, axes = plt.subplots((len(items) + cols - 1) // cols, cols, figsize=(3 * cols, 3.2 * (
        (len(items) + cols - 1) // cols)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (gray, cam, label, pred, p) in zip(axes.flat, items):
        ax.imshow(overlay(gray, cam))
        ax.set_title(f"true {CLASSES[label]} / pred {CLASSES[pred]} ({p:.2f})",
                     fontsize=8, color="black" if label == pred else "red")
    out = Path("outputs/private") / data / f"gradcam_{name}_{split}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"{len(items) - len(errors)} correct, {len(errors)} errors -> {out}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["fake", "real"], default="fake")
    parser.add_argument("--name", required=True)
    parser.add_argument("--final", action="store_true", help="use the test set")
    args = parser.parse_args()
    save_examples(args.name, args.data, "test" if args.final else "val")


if __name__ == "__main__":
    main()
