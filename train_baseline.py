from __future__ import annotations
import argparse, json, pathlib
import joblib, numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader
from torchvision import models
from src.data import CSVDataset, make_transforms
from src.utils import device, set_seed

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--splits_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="artifacts/baseline")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--max_train", type=int, default=0)
    return p.parse_args()

@torch.inference_mode()
def extract(loader, backbone, dev):
    feats, labels = [], []
    for x, y in loader:
        x = x.to(dev)
        f = backbone(x).detach().cpu().numpy()
        feats.append(f); labels.append(y.numpy())
    return np.concatenate(feats,0), np.concatenate(labels,0)

def main():
    args = parse_args()
    set_seed(args.seed)
    out = pathlib.Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    splits = pathlib.Path(args.splits_dir)

    tfm = make_transforms(args.img_size, train=False)
    ds = CSVDataset(splits/"train.csv", tfm=tfm)
    if args.max_train and args.max_train>0:
        ds.items = ds.items[:args.max_train]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    dev = device()
    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    resnet.fc = torch.nn.Identity()
    resnet.to(dev).eval()

    X, y = extract(loader, resnet, dev)
    clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=4000, class_weight="balanced"))])
    clf.fit(X, y)
    joblib.dump({"feature_model":"resnet18_imagenet","clf":clf}, out/"baseline.joblib")
    (out/"train_meta.json").write_text(json.dumps({"seed":args.seed,"img_size":args.img_size,"n_train":int(len(ds))}, indent=2), encoding="utf-8")
    print("Saved baseline to:", out.resolve())

if __name__ == "__main__":
    main()
