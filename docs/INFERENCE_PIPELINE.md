# DINOv3 Inference & Evaluation Architecture

This pipeline adds inference-only utilities to the official DINOv3 repo under `scripts/inference/`.

## Components

- `scripts/inference/run_inference.py`
  - Single image or image-directory feature extraction.
  - Produces embeddings and metadata artifacts.
- `scripts/inference/evaluate_knn.py`
  - Labeled dataset evaluation using k-NN over DINOv3 embeddings.
  - Produces Top-1/Top-5/F1/Balanced Accuracy + per-class report + confusion matrix.

## Input -> Process -> Output

```mermaid
flowchart TD
    A[Input Data]
    A1[Single image file]
    A2[Unlabeled image directory]
    A3[Labeled ImageFolder train/val]

    B[Preprocess]
    B1[Resize + CenterCrop + Normalize]

    C[Backbone]
    C1[DINOv3 model via torch.hub local repo]

    D[Feature Extraction]
    D1[CLS token or Avg Patch token]

    E[Inference Outputs]
    E1[embedding.npy]
    E2[embeddings.npy]
    E3[image_paths.csv]
    E4[summary.json + run_config.json]

    F[Evaluation]
    F1[Train k-NN on train embeddings]
    F2[Predict val labels]

    G[Metrics Outputs]
    G1[metrics.json]
    G2[per_class_report.csv]
    G3[confusion_matrix.csv/.npy]
    G4[val_predictions.csv]

    A1 --> B --> C --> D --> E1
    A2 --> B --> C --> D --> E2
    A2 --> E3
    A2 --> E4
    A3 --> B --> C --> D --> F --> G
```

## Supported Inputs

### Inference (`run_inference.py`)
- `--image /path/to/image.jpg`
- OR `--image-dir /path/to/images/`
- OR `--r-band /path/B04.tif --g-band /path/B03.tif --b-band /path/B02.tif`

Optional:
- `--model` (`dinov3_vitl16`, `dinov3_vitb16`, `dinov3_vits16`, etc.)
- `--weights` (local path or URL)
- `--pooling cls|avg_patch`
- `--profile lvd|sat` (normalization profile)
- `--device auto|cpu|cuda|mps`
- `--band-scale sentinel|auto` (when using explicit bands)

### Evaluation (`evaluate_knn.py`)
Requires ImageFolder-style train/val:

```text
dataset/
  train/
    class_a/*.jpg
    class_b/*.jpg
  val/
    class_a/*.jpg
    class_b/*.jpg
```

Run with:
- `--train-dir dataset/train`
- `--val-dir dataset/val`

## Metrics Generated

- `top1_accuracy`
- `top5_accuracy`
- `macro_f1`
- `balanced_accuracy`
- Per-class precision/recall/f1/support (`per_class_report.csv`)
- Confusion matrix (`confusion_matrix.csv`, `confusion_matrix.npy`)
- Per-sample predictions (`val_predictions.csv`)

## Quick Commands

### 1) Single-image inference
```bash
python scripts/inference/run_inference.py \
  --repo-dir . \
  --model dinov3_vitl16 \
  --weights /absolute/path/to/dinov3_vitl16_weights.pth \
  --image /absolute/path/to/image.jpg \
  --output-dir outputs/inference_single \
  --device auto
```

### 2) Batch inference
```bash
python scripts/inference/run_inference.py \
  --repo-dir . \
  --model dinov3_vitl16 \
  --weights /absolute/path/to/dinov3_vitl16_weights.pth \
  --image-dir /absolute/path/to/images \
  --output-dir outputs/inference_batch \
  --batch-size 32 \
  --device auto
```

### 3) Inference from raw RGB band rasters (Sentinel-2 style)
```bash
python scripts/inference/run_inference.py \
  --repo-dir . \
  --model dinov3_vitl16 \
  --weights /absolute/path/to/dinov3_vitl16_weights.pth \
  --r-band /absolute/path/to/B04.tif \
  --g-band /absolute/path/to/B03.tif \
  --b-band /absolute/path/to/B02.tif \
  --band-scale sentinel \
  --output-dir outputs/inference_rgb_bands \
  --device auto
```

### 4) Evaluation with proper metrics
```bash
python scripts/inference/evaluate_knn.py \
  --repo-dir . \
  --model dinov3_vitl16 \
  --weights /absolute/path/to/dinov3_vitl16_weights.pth \
  --train-dir /absolute/path/to/dataset/train \
  --val-dir /absolute/path/to/dataset/val \
  --output-dir outputs/eval_knn \
  --k 20 \
  --device auto
```

## Notes for Mac

- Prefer `--device mps` on Apple Silicon if available; otherwise CPU is used.
- For large models/images, reduce `--batch-size` to avoid memory pressure.
