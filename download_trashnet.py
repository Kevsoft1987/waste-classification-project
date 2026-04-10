from __future__ import annotations
import argparse, pathlib, subprocess, sys
import requests

TRASHNET_REPO = "https://github.com/garythung/trashnet"
ZIP_URL = "https://github.com/garythung/trashnet/archive/refs/heads/master.zip"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="data")
    return p.parse_args()

def main():
    args = parse_args()
    data_dir = pathlib.Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir/"trashnet"
    if target.exists():
        print("Found:", target.resolve()); return

    try:
        subprocess.check_call(["git","clone","--depth","1",TRASHNET_REPO,str(target)])
        print("Cloned:", target.resolve())
        print("Note: dataset folders are under dataset/ in the repo; move them to data/trashnet/ if needed.")
        return
    except Exception as e:
        print("git clone failed, trying zip:", e)

    try:
        r = requests.get(ZIP_URL, timeout=60)
        r.raise_for_status()
        zip_path = data_dir/"trashnet.zip"
        zip_path.write_bytes(r.content)
        print("Downloaded zip:", zip_path.resolve())
        print("Unzip and arrange folders under data/trashnet/ (cardboard, glass, ...).")
    except Exception as e:
        print("Download failed:", e)
        print("Manual option:", TRASHNET_REPO)
        sys.exit(1)

if __name__ == "__main__":
    main()
