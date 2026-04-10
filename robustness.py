from __future__ import annotations
import argparse, io, json, pathlib, random
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from sklearn.metrics import f1_score
import torch
from torch.utils.data import DataLoader
from torchvision import models
import joblib
from src.data import CSVDataset, make_transforms
from src.utils import CLASSES, device, set_seed

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--splits_dir", type=str, required=True)
    p.add_argument("--model_type", choices=["baseline","finetune"], required=True)
    p.add_argument("--model_dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--n_samples", type=int, default=400)
    return p.parse_args()

def perturb(img: Image.Image, kind: str, rng: random.Random) -> Image.Image:
    if kind == "brightness":
        return ImageEnhance.Brightness(img).enhance(rng.uniform(0.6,1.4))
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5,2.0)))
    if kind == "noise":
        arr = np.array(img).astype(np.float32)
        sigma = rng.uniform(8,20)
        arr = np.clip(arr + np.random.normal(0,sigma,arr.shape), 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    if kind == "jpeg":
        q = rng.randint(25,70)
        buf = io.BytesIO(); img.save(buf, format="JPEG", quality=q); buf.seek(0)
        return Image.open(buf).convert("RGB")
    return img

class PerturbDataset(CSVDataset):
    def __init__(self, base: CSVDataset, kind: str, seed: int):
        self.items = base.items
        self.tfm = base.tfm
        self.kind = kind
        self.rng = random.Random(seed)
    def __getitem__(self, idx: int):
        p, y = self.items[idx]
        img = Image.open(p).convert("RGB")
        img = perturb(img, self.kind, self.rng)
        return self.tfm(img), y

@torch.inference_mode()
def preds_baseline(model_dir: pathlib.Path, loader: DataLoader, dev: str):
    pack = joblib.load(model_dir/"baseline.joblib")
    clf = pack["clf"]
    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    resnet.fc = torch.nn.Identity()
    resnet.to(dev).eval()
    P, Y = [], []
    for x, y in loader:
        x = x.to(dev)
        feats = resnet(x).detach().cpu().numpy()
        P.append(clf.predict(feats)); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)

def build_arch(arch: str):
    if arch == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = torch.nn.Linear(m.fc.in_features, len(CLASSES))
        return m
    m = models.mobilenet_v2(weights=None)
    m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    return m

@torch.inference_mode()
def preds_finetune(model_dir: pathlib.Path, loader: DataLoader, dev: str):
    ckpt = torch.load(model_dir/"best.pt", map_location=dev)
    arch = ckpt.get("arch","resnet18")
    model = build_arch(arch).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    P, Y = [], []
    for x, y in loader:
        x = x.to(dev)
        logits = model(x)
        P.append(torch.argmax(logits, dim=-1).detach().cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)

def main():
    args = parse_args()
    set_seed(args.seed)
    rng = random.Random(args.seed)
    splits = pathlib.Path(args.splits_dir)
    base = CSVDataset(splits/"test.csv", tfm=make_transforms(args.img_size, train=False))
    if args.n_samples and args.n_samples>0 and args.n_samples < len(base.items):
        rng.shuffle(base.items)
        base.items = base.items[:args.n_samples]

    model_dir = pathlib.Path(args.model_dir)
    dev = device()

    def run(ds):
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        if args.model_type == "baseline":
            return preds_baseline(model_dir, loader, dev)
        return preds_finetune(model_dir, loader, dev)

    p0, y0 = run(base)
    f0 = float(f1_score(y0, p0, average="macro"))
    res = {"macro_f1_original":f0, "n_samples":int(len(base.items))}
    for kind in ["brightness","noise","blur","jpeg"]:
        ds = PerturbDataset(base, kind=kind, seed=args.seed)
        p, y = run(ds)
        f = float(f1_score(y, p, average="macro"))
        res[f"macro_f1_{kind}"] = f
        res[f"drop_{kind}"] = f0 - f

    (model_dir/"robustness.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
