from __future__ import annotations
import argparse, csv, pathlib
from typing import List, Tuple
from sklearn.model_selection import train_test_split
from src.utils import CLASS_TO_ID, set_seed

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="data/splits")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--val_size", type=float, default=0.15)
    return p.parse_args()

def list_images(data_dir: pathlib.Path) -> Tuple[List[str], List[int]]:
    X, y = [], []
    for cls, cid in CLASS_TO_ID.items():
        cls_dir = data_dir/cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {cls_dir}")
        for p in cls_dir.glob("*"):
            if p.suffix.lower() in [".jpg",".jpeg",".png",".bmp",".webp"]:
                X.append(str(p.resolve())); y.append(cid)
    return X, y

def write_csv(path: pathlib.Path, items: List[Tuple[str,int]]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["path","label"]); w.writerows(items)

def main():
    args = parse_args()
    set_seed(args.seed)
    data_dir = pathlib.Path(args.data_dir)
    out_dir = pathlib.Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    X, y = list_images(data_dir)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=args.test_size, random_state=args.seed, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=args.val_size, random_state=args.seed, stratify=y_tr)

    write_csv(out_dir/"train.csv", list(zip(X_tr, y_tr)))
    write_csv(out_dir/"val.csv", list(zip(X_va, y_va)))
    write_csv(out_dir/"test.csv", list(zip(X_te, y_te)))
    print("Saved:", out_dir.resolve(), {"train":len(X_tr),"val":len(X_va),"test":len(X_te)})

if __name__ == "__main__":
    main()
