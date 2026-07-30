# Model Checkpoint — `best_model.pt`

> **⚠️ Disclaimer:** This model is an educational portfolio demonstration only — it is **not** intended for medical diagnosis, treatment, or clinical decision-making.

---

## Overview

`best_model.pt` is a PyTorch checkpoint file (~16 MB) that contains the trained weights and metadata for the MRI brain tumor classifier. It is saved to `artifacts/checkpoints/best_model.pt` and is **excluded from version control** via `.gitignore` because model weight files are large binary blobs that don't belong in a Git repository.

---

## What's Inside the Checkpoint

The checkpoint is a Python dictionary serialized with `torch.save()`. It contains the following keys:

| Key | Type | Description |
|---|---|---|
| `model_state` | `OrderedDict` | The `state_dict` of the trained EfficientNet-B0 model — all layer weights and biases. |
| `classes` | `list[str]` | Ordered class labels the model was trained on: `glioma_tumor`, `meningioma_tumor`, `no_tumor`, `pituitary_tumor`. |
| `image_size` | `int` | The input image resolution the model expects (`224`). |
| `architecture` | `str` | The backbone architecture identifier (`efficientnet_b0`). |
| `best_val_accuracy` | `float` | *(Training only)* The best validation accuracy achieved during training. |
| `checkpoint_source` | `str` | *(Demo only)* URL of the upstream repository the demo weights were converted from. |
| `source_commit` | `str` | *(Demo only)* The exact Git commit SHA of the upstream checkpoint. |
| `intended_use` | `str` | *(Demo only)* A reminder that this model is for educational purposes only. |

---

## Model Architecture

The model is built on **EfficientNet-B0**, a compact and efficient convolutional neural network pre-trained on ImageNet. The final classification head is replaced with a single fully connected layer:

```
EfficientNet-B0 (frozen backbone during early epochs)
  └── features        : Pre-trained convolutional feature extractor
  └── classifier[1]   : nn.Linear(1280, 4)  ← replaced for 4-class MRI classification
```

### Training Strategy

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 3×10⁻⁴ |
| Weight decay | 1×10⁻⁴ |
| Batch size | 24 |
| Epochs | 12 |
| Frozen backbone epochs | 2 (transfer learning warm-up) |
| Scheduler | ReduceLROnPlateau (patience=2, factor=0.5) |
| Loss | CrossEntropyLoss with inverse-frequency class weights |
| Input size | 224 × 224 RGB |
| Seed | 42 |

---

## How to Obtain the Checkpoint

You have **two options**:

### Option 1 — Download the Pre-trained Demo Model

Run the provided download script to fetch and convert a publicly available checkpoint:

```bash
python scripts/download_demo_model.py
```

This downloads weights from [`uditmahato/brain_tumor_detection`](https://github.com/uditmahato/brain_tumor_detection) (commit `4398e85`), converts the key names to match this project's architecture, and saves the result to `artifacts/checkpoints/best_model.pt`.

### Option 2 — Train Your Own Model

1. **Prepare the dataset** — place MRI images into `data/processed/{train,val,test}/<class>/` following the ImageFolder convention.

2. **Train** — run training with the provided config:

   ```bash
   python -m mri_classifier.train --config configs/train.json
   ```

3. The best checkpoint (by validation accuracy) is automatically saved to `artifacts/checkpoints/best_model.pt`.

---

## How the App Loads the Checkpoint

At inference time, `MRIPredictor` (in `src/mri_classifier/inference.py`) loads the checkpoint like this:

```python
checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
classes    = checkpoint["classes"]       # e.g. ["glioma_tumor", ...]
image_size = checkpoint["image_size"]    # 224
model      = create_model(len(classes), pretrained=False)
model.load_state_dict(checkpoint["model_state"])
model.eval()
```

The Streamlit app (`app.py`) reads the checkpoint path from the environment variable `MRI_MODEL_PATH`, falling back to `artifacts/checkpoints/best_model.pt` if unset.

---

## Why It's Not in the Repository

Model weight files are **binary blobs** that:

- Are large (~16 MB+) and grow with each retrain, bloating Git history.
- Can be regenerated deterministically from source code + data + config.
- May carry licensing restrictions from the upstream dataset or pre-trained weights.

Instead, this project provides:

- A **download script** (`scripts/download_demo_model.py`) for quick setup.
- A **training pipeline** (`src/mri_classifier/train.py`) for full reproducibility.
- A **Dockerfile** that bundles the checkpoint at build time for deployment.

---

## Dataset Attribution

The demo checkpoint was trained on the four-class brain tumor MRI dataset published alongside [uditmahato/brain_tumor_detection](https://github.com/uditmahato/brain_tumor_detection). Confirm the upstream dataset's terms before redistributing or using beyond educational purposes.
