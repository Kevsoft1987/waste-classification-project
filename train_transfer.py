from __future__ import annotations

import argparse
import json
import pathlib
from typing import Tuple, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm
from sklearn.metrics import f1_score

from src.data import CSVDataset, make_transforms
from src.utils import CLASSES, device, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--splits_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="artifacts/finetune")
    p.add_argument("--arch", choices=["resnet18", "mobilenet_v2"], default="resnet18")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--freeze_backbone_epochs", type=int, default=1)
    return p.parse_args()


def build_model(arch: str) -> nn.Module:
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
        return m
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    return m


def freeze_backbone(m: nn.Module, arch: str, freeze: bool) -> None:
    for name, p in m.named_parameters():
        head = name.startswith("fc.") if arch == "resnet18" else name.startswith("classifier.")
        if not head:
            p.requires_grad = not freeze


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, dev: str) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    P, Y = [], []
    for x, y in loader:
        x = x.to(dev)
        logits = model(x)
        p = torch.argmax(logits, dim=-1).detach().cpu().numpy()
        P.append(p)
        Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


@torch.inference_mode()
def eval_loss(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, dev: str) -> float:
    """Compute average loss over a loader."""
    model.eval()
    total_loss = 0.0
    total_n = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        logits = model(x)
        loss = loss_fn(logits, y)
        bs = int(x.size(0))
        total_loss += float(loss.detach().cpu().item()) * bs
        total_n += bs
    return total_loss / max(1, total_n)


def main():
    args = parse_args()
    set_seed(args.seed)

    out = pathlib.Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = pathlib.Path(args.splits_dir)

    tr_ds = CSVDataset(splits / "train.csv", tfm=make_transforms(args.img_size, train=True))
    va_ds = CSVDataset(splits / "val.csv", tfm=make_transforms(args.img_size, train=False))
    tr = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    va = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    dev = device()
    model = build_model(args.arch).to(dev)
    loss_fn = nn.CrossEntropyLoss()

    # NEW: history for plotting loss curves
    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    history_path = out / "history.json"

    # Phase 1: freeze backbone
    freeze_backbone(model, args.arch, freeze=True)
    opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=0.01
    )

    best_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        # Phase 2: unfreeze backbone
        if epoch == args.freeze_backbone_epochs + 1:
            freeze_backbone(model, args.arch, freeze=False)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

        # ---- TRAIN ----
        model.train()
        total_loss = 0.0
        total_n = 0

        pbar = tqdm(tr, desc=f"epoch {epoch}/{args.epochs}")
        for x, y in pbar:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()

            bs = int(x.size(0))
            total_loss += float(loss.detach().cpu().item()) * bs
            total_n += bs

            pbar.set_postfix(loss=float(loss.detach().cpu().item()))

        train_loss_epoch = total_loss / max(1, total_n)

        # ---- VALIDATE (loss + macro-F1) ----
        val_loss_epoch = eval_loss(model, va, loss_fn, dev)
        p, y = predict(model, va, dev)
        f1 = float(f1_score(y, p, average="macro"))

        # ---- SAVE BEST ----
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"arch": args.arch, "state_dict": model.state_dict()}, out / "best.pt")

        # ---- LOG ----
        history["train_loss"].append(float(train_loss_epoch))
        history["val_loss"].append(float(val_loss_epoch))
        history["val_macro_f1"].append(float(f1))
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        print(json.dumps({
            "epoch": epoch,
            "train_loss": train_loss_epoch,
            "val_loss": val_loss_epoch,
            "val_macro_f1": f1,
            "best_macro_f1": best_f1
        }))

    # Save last checkpoint + meta
    torch.save({"arch": args.arch, "state_dict": model.state_dict()}, out / "last.pt")
    (out / "meta.json").write_text(
        json.dumps({
            "arch": args.arch,
            "classes": CLASSES,
            "img_size": args.img_size,
            "seed": args.seed,
            "best_macro_f1_val": best_f1
        }, indent=2),
        encoding="utf-8"
    )

    print("Saved fine-tuned model to:", out.resolve())
    print("Saved training history to:", history_path.resolve())


if __name__ == "__main__":
    main()