from __future__ import annotations
import argparse, pathlib
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch
from torchvision import models, transforms
from src.gradcam import GradCAM
from src.utils import CLASSES, device

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", type=str, required=True)
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--img_size", type=int, default=224)
    return p.parse_args()

def build_arch(arch: str):
    if arch == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = torch.nn.Linear(m.fc.in_features, len(CLASSES))
        target = m.layer4[-1].conv2
        return m, target
    m = models.mobilenet_v2(weights=None)
    m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    target = m.features[-1][0]
    return m, target

def main():
    args = parse_args()
    model_dir = pathlib.Path(args.model_dir)
    dev = device()
    ckpt = torch.load(model_dir/"best.pt", map_location=dev)
    arch = ckpt.get("arch","resnet18")
    model, target = build_arch(arch)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()

    tfm = transforms.Compose([
        transforms.Resize((args.img_size,args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    img = Image.open(args.image).convert("RGB")
    x = tfm(img).unsqueeze(0).to(dev)

    with torch.inference_mode():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        pred = int(np.argmax(probs))

    cam = GradCAM(model, target)(x, class_idx=pred)

    fig = plt.figure()
    plt.subplot(1,2,1)
    plt.imshow(img.resize((args.img_size,args.img_size)))
    plt.title(f"Pred: {CLASSES[pred]} ({probs[pred]:.2f})"); plt.axis("off")
    plt.subplot(1,2,2)
    plt.imshow(img.resize((args.img_size,args.img_size)))
    plt.imshow(cam, alpha=0.45)
    plt.title("Grad-CAM"); plt.axis("off")
    out_path = model_dir/"gradcam_overlay.png"
    plt.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)
    print("Saved:", out_path.resolve())

if __name__ == "__main__":
    main()
