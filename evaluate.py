from __future__ import annotations
import argparse, json, pathlib
import joblib, numpy as np, matplotlib.pyplot as plt, torch
from sklearn.metrics import confusion_matrix, f1_score, classification_report
from torch.utils.data import DataLoader
from torchvision import models
from src.data import CSVDataset, make_transforms
from src.utils import CLASSES, device, set_seed

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--splits_dir", type=str, required=True)
    p.add_argument("--model_type", choices=["baseline","finetune"], required=True)
    p.add_argument("--model_dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--max_test", type=int, default=0)
    return p.parse_args()

def save_cm(cm, out_path):
    fig = plt.figure()
    plt.imshow(cm); plt.title("Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    plt.yticks(range(len(CLASSES)), CLASSES)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i,j]), ha="center", va="center")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

@torch.inference_mode()
def eval_baseline(model_dir, loader, dev):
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

def build_arch(arch):
    if arch == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = torch.nn.Linear(m.fc.in_features, len(CLASSES))
        return m
    m = models.mobilenet_v2(weights=None)
    m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    return m

@torch.inference_mode()
def eval_finetune(model_dir, loader, dev):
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
    splits = pathlib.Path(args.splits_dir)
    ds = CSVDataset(splits/"test.csv", tfm=make_transforms(args.img_size, train=False))
    if args.max_test and args.max_test>0:
        ds.items = ds.items[:args.max_test]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    dev = device()
    model_dir = pathlib.Path(args.model_dir)

    if args.model_type == "baseline":
        y_pred, y_true = eval_baseline(model_dir, loader, dev)
    else:
        y_pred, y_true = eval_finetune(model_dir, loader, dev)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)

    out = {"macro_f1":macro_f1,"confusion_matrix":cm.tolist(),"classification_report":report,"n_test":int(len(ds)),"model_type":args.model_type}
    (model_dir/"metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    save_cm(cm, model_dir/"confusion_matrix.png")
    print(json.dumps({"macro_f1":macro_f1,"n_test":int(len(ds))}, indent=2))
    print("Saved metrics to:", model_dir.resolve())

if __name__ == "__main__":
    main()
