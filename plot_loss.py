import json
from pathlib import Path
import matplotlib.pyplot as plt

HISTORY_PATH = Path("artifacts/finetune/history.json")

def main():
    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            f"{HISTORY_PATH} not found. Re-run train_transfer.py after adding history logging."
        )

    hist = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    train_loss = hist.get("train_loss", [])
    val_loss = hist.get("val_loss", [])

    if not train_loss:
        raise RuntimeError("history.json has no train_loss values.")

    epochs = list(range(1, len(train_loss) + 1))

    plt.figure()
    plt.plot(epochs, train_loss, label="Train loss")
    if val_loss and len(val_loss) == len(train_loss):
        plt.plot(epochs, val_loss, label="Val loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.legend()
    plt.grid(True, linewidth=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()