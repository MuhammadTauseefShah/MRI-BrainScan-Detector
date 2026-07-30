# MRI Brain Tumor Classifier

An end-to-end deep-learning portfolio project for classifying brain MRI scans into **glioma**, **meningioma**, **pituitary**, or **no tumor** classes. It includes transfer-learning training, explainability via Grad-CAM, a Streamlit prediction UI, Docker support, and a CI quality check.

> Educational portfolio project only. It is **not** a medical device and must not be used for diagnosis or clinical decisions.

## What this project demonstrates

- Transfer learning with EfficientNet-B0 and PyTorch
- Reproducible experiments, checkpoint metadata, and class-weighted loss
- Explainable predictions with Grad-CAM heatmaps
- A shareable Streamlit demo and containerized deployment path

## Project structure

```text
.
├── app.py                         # Streamlit demo
├── configs/train.json             # Experiment configuration
├── artifacts/                     # Generated model and reports (ignored)
├── src/mri_classifier/
│   ├── model.py                    # EfficientNet model factory
│   ├── data.py                     # Transforms and dataset loading
│   ├── config.py                   # Training configuration dataclass
│   ├── train.py                    # Training entry point
│   ├── inference.py                # Checkpoint loading, prediction, Grad-CAM
│   └── ui.py                       # Image upload helpers
├── scripts/download_demo_model.py  # Fetches the demo checkpoint
├── tests/                          # Lightweight checks
├── Dockerfile                      # Containerised deployment
└── .github/workflows/quality.yml   # CI
```

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# Download the demo checkpoint (skip if you already have one)
python scripts/download_demo_model.py

# Train your own model (GPU is used automatically when available)
python -m mri_classifier.train --config configs/train.json

# Launch the portfolio demo
streamlit run app.py
```

The first model run may download ImageNet weights. To train completely offline, set `"pretrained": false` in `configs/train.json`.

## Reproducibility and results

Edit [configs/train.json](configs/train.json) to record experiment choices. Each run writes:

- `artifacts/checkpoints/best_model.pt` — checkpoint plus labels and preprocessing metadata
- `artifacts/history.json` and `artifacts/training_history.png` — loss/accuracy curves

## Included demo checkpoint

For a runnable demo, `artifacts/checkpoints/best_model.pt` contains an EfficientNet-B0 checkpoint converted into this project's metadata format. Its source was the four-class MRI checkpoint published in [uditmahato/brain_tumor_detection at commit `4398e85`](https://github.com/uditmahato/brain_tumor_detection/tree/4398e85a9c138e2a15b91f6bf970bd719af3dcf6), which labels classes as glioma, meningioma, no tumor, and pituitary. Run `python scripts/download_demo_model.py` to restore it after a fresh clone. It is included for UI demonstration only, has not been independently validated, and must be replaced by a model trained and evaluated under your own data-governance process before any real-world use.

## Docker

```bash
docker build -t mri-brain-classifier .
docker run --rm -p 8501:8501 -v ${PWD}/artifacts:/app/artifacts mri-brain-classifier
```

The UI requires a trained checkpoint at `artifacts/checkpoints/best_model.pt` (or set `MRI_MODEL_PATH`).

## Responsible use

MRI classification requires clinical validation, external testing across scanners and populations, bias analysis, calibrated uncertainty, and expert oversight. This repository is a learning and demonstration project—not a substitute for a radiologist.
