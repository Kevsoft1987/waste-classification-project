# Computer Vision Project: Smart Waste Sorting (TrashNet) — Complete Template

Build a trash image classifier (6 classes) with:
- Baseline: frozen ResNet18 features + Logistic Regression
- Strong model: transfer learning (fine-tune ResNet18 or MobileNetV2)
- Explainability: Grad-CAM heatmap overlay
- Evaluation: macro-F1 + confusion matrix
- Robustness tests: brightness/noise/blur/JPEG compression
- Demo UI: Streamlit

Dataset (TrashNet): https://github.com/garythung/trashnet

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Download dataset
```bash
python scripts/download_trashnet.py --data_dir data
```
Arrange folders as:
data/trashnet/cardboard, glass, metal, paper, plastic, trash

## Split
```bash
python scripts/prepare_data.py --data_dir data/trashnet --out_dir data/splits
```

## Train + Evaluate
Baseline:
```bash
python scripts/train_baseline.py --splits_dir data/splits --output_dir artifacts/baseline
python scripts/evaluate.py --splits_dir data/splits --model_type baseline --model_dir artifacts/baseline
```

Fine-tune:
```bash
python scripts/train_transfer.py --splits_dir data/splits --output_dir artifacts/finetune --epochs 8 --arch resnet18
python scripts/evaluate.py --splits_dir data/splits --model_type finetune --model_dir artifacts/finetune
```

Robustness:
```bash
python scripts/robustness.py --splits_dir data/splits --model_type finetune --model_dir artifacts/finetune --n_samples 400
```

Grad-CAM:
```bash
python scripts/explain_gradcam.py --model_dir artifacts/finetune --image path/to/image.jpg
```

Demo:
```bash
streamlit run app/app.py
```
